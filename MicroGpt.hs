-- Haskell port of microgpt.py by Andrej Karpathy
-- Original: https://gist.githubusercontent.com/karpathy/8627fe009c40f57531cb18360106ce95/raw/14fb038816c7aae0bb9342c2dbf1a51dd134a5ff/microgpt.py
{-# LANGUAGE ScopedTypeVariables #-}
module Main where

import Control.Monad          (forM, forM_, foldM, replicateM, unless, zipWithM)
import Data.Array.IO          (IOArray, newListArray, readArray, writeArray, getElems)
import Data.IORef
import Data.IntSet             (IntSet)
import qualified Data.IntSet   as IntSet
import Data.List               (sort, nub, elemIndex)
import Data.Map.Strict         (Map)
import qualified Data.Map.Strict as Map
import Data.Maybe              (fromJust)
import System.Directory        (doesFileExist)
import System.IO               (hFlush, stdout)
import System.IO.Unsafe        (unsafePerformIO)
import System.Process          (callCommand)
import System.Random
import Text.Printf             (printf)

--------------------------------------------------------------------------------
-- Global mutable state: unique node IDs and PRNG (mirrors Python global random)
--------------------------------------------------------------------------------

{-# NOINLINE gIdRef #-}
gIdRef :: IORef Int
gIdRef = unsafePerformIO (newIORef 0)

{-# NOINLINE gGenRef #-}
gGenRef :: IORef StdGen
gGenRef = unsafePerformIO (newIORef (mkStdGen 42))

freshId :: IO Int
freshId = atomicModifyIORef' gIdRef (\n -> (n + 1, n))

--------------------------------------------------------------------------------
-- Autograd: scalar Value node with reverse-mode differentiation
--------------------------------------------------------------------------------

data Value = Value
  { vId   :: {-# UNPACK #-} !Int
  , vDRef :: !(IORef Double)   -- scalar (mutable so the optimizer can update params)
  , vGRef :: !(IORef Double)   -- gradient accumulator
  , vCh   :: [Value]           -- children in computation graph
  , vLG   :: [Double]          -- local gradients dself/dchild_i, computed at node creation
  }

rd :: Value -> IO Double
rd = readIORef . vDRef

-- Leaf node: parameter or constant (no children)
leaf :: Double -> IO Value
leaf d = Value <$> freshId <*> newIORef d <*> newIORef 0 <*> pure [] <*> pure []

-- Interior operation node
opV :: Double -> [Value] -> [Double] -> IO Value
opV d cs lgs = Value <$> freshId <*> newIORef d <*> newIORef 0 <*> pure cs <*> pure lgs

-- Primitive operations (forward + local-grad bookkeeping)
(.+.) :: Value -> Value -> IO Value
a .+. b = do da <- rd a; db <- rd b; opV (da + db) [a, b] [1, 1]

(.*.) :: Value -> Value -> IO Value
a .*. b = do da <- rd a; db <- rd b; opV (da * db) [a, b] [db, da]

powV :: Value -> Double -> IO Value
powV a e = do da <- rd a; opV (da ** e) [a] [e * da ** (e - 1)]

logV :: Value -> IO Value
logV a = do da <- rd a; opV (log da) [a] [1 / da]

expV :: Value -> IO Value
expV a = do da <- rd a; let ea = exp da in opV ea [a] [ea]

reluV :: Value -> IO Value
reluV a = do da <- rd a; opV (max 0 da) [a] [if da > 0 then 1 else 0]

-- Derived operations
(.+) :: Value -> Double -> IO Value
v .+ s = leaf s >>= (v .+.)

(.*) :: Value -> Double -> IO Value
v .* s = leaf s >>= (v .*.)

negV :: Value -> IO Value
negV a = a .* (-1)

(.-.) :: Value -> Value -> IO Value
a .-. b = negV b >>= (a .+.)

(./.) :: Value -> Value -> IO Value
a ./. b = powV b (-1) >>= (a .*.)

sumVs :: [Value] -> IO Value
sumVs []     = leaf 0
sumVs (v:vs) = foldM (.+.) v vs

dotV :: [Value] -> [Value] -> IO Value
dotV xs ys = zipWithM (.*.) xs ys >>= sumVs

-- Reverse-mode pass: accumulate gradients from root to leaves
backward :: Value -> IO ()
backward root = do
  topo <- buildTopo root
  writeIORef (vGRef root) 1
  forM_ topo $ \v -> do
    g <- readIORef (vGRef v)
    forM_ (zip (vCh v) (vLG v)) $ \(child, lg) ->
      modifyIORef' (vGRef child) (+ lg * g)

-- Post-order DFS; prepending gives [root, ..., leaves] = reversed(Python topo)
buildTopo :: Value -> IO [Value]
buildTopo root = do
  visitedRef <- newIORef IntSet.empty
  topoRef    <- newIORef []
  let go v = do
        vis <- readIORef visitedRef
        unless (IntSet.member (vId v) vis) $ do
          modifyIORef' visitedRef (IntSet.insert (vId v))
          forM_ (vCh v) go
          modifyIORef' topoRef (v :)
  go root
  readIORef topoRef

--------------------------------------------------------------------------------
-- Random utilities
--------------------------------------------------------------------------------

-- N(0, std) via Box-Muller transform
gauss :: Double -> IO Double
gauss std = do
  gen <- readIORef gGenRef
  let (u1, g1) = randomR (1e-10, 1.0) gen
      (u2, g2) = randomR (0.0,   1.0) g1
      z        = sqrt (-2 * log u1) * cos (2 * pi * u2)
  writeIORef gGenRef g2
  return (std * z)

randDouble :: (Double, Double) -> IO Double
randDouble rng = do
  gen <- readIORef gGenRef
  let (v, gen') = randomR rng gen
  writeIORef gGenRef gen'
  return v

-- Categorical sample proportional to weights (mirrors random.choices)
weightedSample :: [Double] -> IO Int
weightedSample ws = do
  u <- randDouble (0, sum ws)
  let idx = length (takeWhile (< u) (scanl1 (+) ws))
  return (min idx (length ws - 1))

-- Fisher-Yates shuffle (mirrors random.shuffle)
shuffleList :: forall a. [a] -> IO [a]
shuffleList xs = do
  arr <- newListArray (0, n - 1) xs :: IO (IOArray Int a)
  forM_ [n - 1, n - 2 .. 1] $ \i -> do
    gen <- readIORef gGenRef
    let (j, gen') = randomR (0, i) gen
    writeIORef gGenRef gen'
    vi <- readArray arr i
    vj <- readArray arr j
    writeArray arr i vj
    writeArray arr j vi
  getElems arr
  where n = length xs

--------------------------------------------------------------------------------
-- Hyperparameters (matching the Python defaults)
--------------------------------------------------------------------------------

nLayer, nEmbd, blockSize, nHead, headDim :: Int
nLayer    = 1
nEmbd     = 16
blockSize = 16
nHead     = 4
headDim   = nEmbd `div` nHead   -- 4

--------------------------------------------------------------------------------
-- Named weight matrices (state dict)
--------------------------------------------------------------------------------

type Matrix    = [[Value]]
type StateDict = Map String Matrix

initMatrix :: Int -> Int -> IO Matrix
initMatrix nout nin = replicateM nout (replicateM nin (gauss 0.08 >>= leaf))

initStateDict :: Int -> IO StateDict
initStateDict vocabSz = do
  wte    <- initMatrix vocabSz nEmbd
  wpe    <- initMatrix blockSize nEmbd
  lmHead <- initMatrix vocabSz nEmbd
  layerEntries <- fmap concat $ forM [0 .. nLayer - 1] $ \i -> do
    let lk k = "layer" ++ show i ++ "." ++ k
    attnWQ <- initMatrix nEmbd nEmbd
    attnWK <- initMatrix nEmbd nEmbd
    attnWV <- initMatrix nEmbd nEmbd
    attnWO <- initMatrix nEmbd nEmbd
    mlpFc1 <- initMatrix (4 * nEmbd) nEmbd
    mlpFc2 <- initMatrix nEmbd (4 * nEmbd)
    return [ (lk "attn_wq", attnWQ), (lk "attn_wk", attnWK)
           , (lk "attn_wv", attnWV), (lk "attn_wo", attnWO)
           , (lk "mlp_fc1", mlpFc1), (lk "mlp_fc2", mlpFc2) ]
  return $ Map.fromList $
    [("wte", wte), ("wpe", wpe), ("lm_head", lmHead)] ++ layerEntries

allParams :: StateDict -> [Value]
allParams sd = [p | mat <- Map.elems sd, row <- mat, p <- row]

--------------------------------------------------------------------------------
-- Neural network layers
--------------------------------------------------------------------------------

type LayerCache = IORef [[Value]]   -- KV cache: list of past vectors per layer

-- Numerically-stable softmax over a list of Value nodes
softmaxV :: [Value] -> IO [Value]
softmaxV logits = do
  ds <- mapM rd logits
  let maxD = maximum ds
  exps <- forM logits $ \v -> do
    mv <- leaf maxD
    v .-. mv >>= expV
  total <- sumVs exps
  mapM (./. total) exps

-- Pure softmax on Doubles (used during inference to avoid unnecessary graph nodes)
softmaxPlain :: Double -> [Double] -> [Double]
softmaxPlain temperature xs =
  let scaled = map (/ temperature) xs
      m      = maximum scaled
      es     = map (\x -> exp (x - m)) scaled
      tot    = sum es
  in  map (/ tot) es

-- RMS normalization  (no learnable scale; matches the Python rmsnorm)
rmsnorm :: [Value] -> IO [Value]
rmsnorm x = do
  squares <- mapM (\xi -> xi .*. xi) x
  sqSum   <- sumVs squares
  nLeaf   <- leaf (fromIntegral (length x))
  ms      <- sqSum ./. nLeaf
  msEps   <- ms .+ 1e-5
  scale   <- powV msEps (-0.5)
  mapM (.*. scale) x

-- Linear projection: y_i = sum_j(w[i][j] * x[j])
linearV :: [Value] -> Matrix -> IO [Value]
linearV x w = forM w (dotV x)

-- Forward one token through the transformer, updating the per-layer KV caches
gptStep
  :: StateDict
  -> [LayerCache]   -- key caches,   one per layer
  -> [LayerCache]   -- value caches, one per layer
  -> Int -> Int     -- token_id, pos_id
  -> IO [Value]     -- logits over vocab
gptStep sd kCaches vCaches tokenId posId = do
  let tokEmb = (sd Map.! "wte") !! tokenId
      posEmb = (sd Map.! "wpe") !! posId
  x <- zipWithM (.+.) tokEmb posEmb
  x <- rmsnorm x
  x <- foldM (transformerBlock sd kCaches vCaches) x [0 .. nLayer - 1]
  linearV x (sd Map.! "lm_head")

-- One transformer layer: multi-head self-attention + MLP, both with residuals
transformerBlock
  :: StateDict
  -> [LayerCache]
  -> [LayerCache]
  -> [Value] -> Int
  -> IO [Value]
transformerBlock sd kCaches vCaches x li = do
  let kCache = kCaches !! li
      vCache = vCaches !! li
      pre    = "layer" ++ show li ++ "."
      slc s l = take l . drop s

  -- Multi-head causal self-attention
  let xResid = x
  xN <- rmsnorm x
  q  <- linearV xN (sd Map.! (pre ++ "attn_wq"))
  k  <- linearV xN (sd Map.! (pre ++ "attn_wk"))
  v  <- linearV xN (sd Map.! (pre ++ "attn_wv"))
  modifyIORef' kCache (++ [k])
  modifyIORef' vCache (++ [v])
  allK <- readIORef kCache   -- [[Value]], one entry per past token
  allV <- readIORef vCache

  let sqrtHD = sqrt (fromIntegral headDim) :: Double
  headOuts <- forM [0 .. nHead - 1] $ \h -> do
    let hs = h * headDim
        qH = slc hs headDim q
        kH = map (slc hs headDim) allK
        vH = map (slc hs headDim) allV
    attnLogits <- forM kH $ \kT -> do
      d    <- dotV qH kT
      sqHV <- leaf sqrtHD
      d ./. sqHV
    attnWeights <- softmaxV attnLogits
    forM [0 .. headDim - 1] $ \j ->
      mapM (\(w, vT) -> w .*. (vT !! j)) (zip attnWeights vH) >>= sumVs

  xAttnOut <- linearV (concat headOuts) (sd Map.! (pre ++ "attn_wo"))
  x'       <- zipWithM (.+.) xAttnOut xResid

  -- Feed-forward MLP: fc1 -> ReLU -> fc2
  let xResid2 = x'
  xN2     <- rmsnorm x'
  xMlp    <- linearV xN2  (sd Map.! (pre ++ "mlp_fc1"))
  xMlpR   <- mapM reluV xMlp
  xMlpOut <- linearV xMlpR (sd Map.! (pre ++ "mlp_fc2"))
  zipWithM (.+.) xMlpOut xResid2

--------------------------------------------------------------------------------
-- Formatting helpers
--------------------------------------------------------------------------------

padL :: Int -> Int -> String
padL w n = let s = show n in replicate (w - length s) ' ' ++ s

showF4 :: Double -> String
showF4 x = (printf "%.4f" x :: String)

--------------------------------------------------------------------------------
-- Main: load data, train, sample
--------------------------------------------------------------------------------

main :: IO ()
main = do
  -- ---------- Dataset ----------
  exists <- doesFileExist "input.txt"
  unless exists $
    callCommand "curl -fsSL -o input.txt \
      \https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt"
  content <- readFile "input.txt"
  let rawDocs = filter (not . null) (lines content)
  docs <- shuffleList rawDocs
  putStrLn $ "num docs: " ++ show (length docs)

  let uchars    = sort . nub . concat $ docs
      bos       = length uchars
      vocabSz   = length uchars + 1
      charToTok = fromJust . (`elemIndex` uchars)
      tokToChar i = uchars !! i
  putStrLn $ "vocab size: " ++ show vocabSz

  -- ---------- Model ----------
  sd <- initStateDict vocabSz
  let params = allParams sd
  putStrLn $ "num params: " ++ show (length params)

  -- ---------- Adam buffers ----------
  mBufs <- replicateM (length params) (newIORef 0.0)
  vBufs <- replicateM (length params) (newIORef 0.0)

  -- ---------- Training ----------
  let numSteps = 1000
      lr       = 0.01  :: Double
      beta1    = 0.85  :: Double
      beta2    = 0.99  :: Double
      epsAdam  = 1e-8  :: Double

  forM_ [0 .. numSteps - 1] $ \step -> do
    let doc    = docs !! (step `mod` length docs)
        tokens = [bos] ++ map charToTok doc ++ [bos]
        n      = min blockSize (length tokens - 1)

    kCaches <- replicateM nLayer (newIORef [])
    vCaches <- replicateM nLayer (newIORef [])

    -- Forward pass: build computation graph and compute loss
    losses <- forM [0 .. n - 1] $ \posId -> do
      let tokenId  = tokens !! posId
          targetId = tokens !! (posId + 1)
      logits <- gptStep sd kCaches vCaches tokenId posId
      probs  <- softmaxV logits
      logV (probs !! targetId) >>= negV   -- -log(p_target)

    lossSum <- sumVs losses
    loss    <- lossSum .* (1 / fromIntegral n)

    -- Backward pass
    backward loss

    -- Adam update with linear LR decay
    let lrT = lr * (1 - fromIntegral step / fromIntegral numSteps)
    forM_ (zip3 params mBufs vBufs) $ \(p, mBuf, vBuf) -> do
      g <- readIORef (vGRef p)
      m <- readIORef mBuf
      v <- readIORef vBuf
      let m'    = beta1 * m + (1 - beta1) * g
          v'    = beta2 * v + (1 - beta2) * g * g
          mHat  = m' / (1 - beta1 ^ (step + 1))
          vHat  = v' / (1 - beta2 ^ (step + 1))
          delta = lrT * mHat / (sqrt vHat + epsAdam)
      writeIORef mBuf m'
      writeIORef vBuf v'
      modifyIORef' (vDRef p) (subtract delta)
      writeIORef (vGRef p) 0

    lossD <- rd loss
    putStr $ "\rstep " ++ padL 4 (step + 1) ++ " / " ++ show numSteps
          ++ " | loss " ++ showF4 lossD
    hFlush stdout

  putStrLn ""

  -- ---------- Inference ----------
  let temperature = 0.5 :: Double
  putStrLn "--- inference (new, hallucinated names) ---"

  let generate kcs vcs tokenId posId acc
        | posId >= blockSize = return (reverse acc)
        | otherwise = do
            logits  <- gptStep sd kcs vcs tokenId posId
            logitDs <- mapM rd logits
            let probs = softmaxPlain temperature logitDs
            nextTok <- weightedSample probs
            if nextTok == bos
              then return (reverse acc)
              else generate kcs vcs nextTok (posId + 1) (tokToChar nextTok : acc)

  forM_ [1 .. 20] $ \sampleIdx -> do
    kcs <- replicateM nLayer (newIORef [])
    vcs <- replicateM nLayer (newIORef [])
    sample <- generate kcs vcs bos 0 []
    putStrLn $ "sample " ++ padL 2 sampleIdx ++ ": " ++ sample
