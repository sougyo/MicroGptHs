-- Haskell port of microgpt.py by Andrej Karpathy
-- Original: https://gist.githubusercontent.com/karpathy/8627fe009c40f57531cb18360106ce95/raw/14fb038816c7aae0bb9342c2dbf1a51dd134a5ff/microgpt.py
{-# LANGUAGE ScopedTypeVariables #-}
module Main where

import Control.Monad               (forM, forM_, foldM, replicateM, unless, zipWithM)
import Control.Monad.State.Strict  (State, get, modify, evalState)
import Data.Array.IO               (IOArray, newListArray, readArray, writeArray, getElems)
import Data.IORef                  (IORef, newIORef, readIORef, writeIORef)
import Data.IntSet                 (IntSet)
import qualified Data.IntSet       as IntSet
import Data.List                   (foldl', scanl', sort, nub, elemIndex)
import Data.IntMap.Strict          (IntMap)
import qualified Data.IntMap.Strict as IntMap
import Data.Map.Strict             (Map)
import qualified Data.Map.Strict   as Map
import Data.Maybe                  (fromJust)
import System.Directory            (doesFileExist)
import System.IO                   (hFlush, stdout)
import System.IO.Unsafe            (unsafePerformIO)
import System.Process              (callCommand)
import System.Random
import Text.Printf                 (printf)

--------------------------------------------------------------------------------
-- IO: global PRNG (only randomness crosses the pure/IO boundary)
--------------------------------------------------------------------------------

{-# NOINLINE gGenRef #-}
gGenRef :: IORef StdGen
gGenRef = unsafePerformIO (newIORef (mkStdGen 42))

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

weightedSample :: [Double] -> IO Int
weightedSample ws = do
  u <- randDouble (0, sum ws)
  let idx = length (takeWhile (< u) (scanl1 (+) ws))
  return (min idx (length ws - 1))

shuffleList :: forall a. [a] -> IO [a]
shuffleList xs = do
  arr <- newListArray (0, n - 1) xs :: IO (IOArray Int a)
  forM_ [n - 1, n - 2 .. 1] $ \i -> do
    gen <- readIORef gGenRef
    let (j, gen') = randomR (0, i) gen
    writeIORef gGenRef gen'
    vi <- readArray arr i; vj <- readArray arr j
    writeArray arr i vj;   writeArray arr j vi
  getElems arr
  where n = length xs

--------------------------------------------------------------------------------
-- Pure autograd: explicit computation graph + topological backward pass
--
-- Each Node stores its children and local gradients (∂self/∂child_i).
-- `backward` does one toposort pass — shared nodes (e.g. scale in rmsnorm,
-- totalInv in softmax) accumulate all upstream gradients before propagating,
-- giving the same O(N) complexity as the original IORef-based version.
--
-- Param nodes use their ParamId as nodeId. Interior nodes get fresh IDs
-- from `FwdM = State Int`, starting at numParams so there is no collision.
--------------------------------------------------------------------------------

type ParamId = Int
type GradMap = IntMap Double   -- nodeId → grad; param nodeIds ∈ [0, numParams)

data Node = Node
  { nodeId       :: {-# UNPACK #-} !Int
  , nodeVal      :: {-# UNPACK #-} !Double
  , nodeChildren :: [(Node, Double)]   -- (child, ∂self/∂child)
  }

-- Param leaf: nodeId = paramId so gradients land at the right key in GradMap
paramN :: IntMap Double -> ParamId -> Node
paramN ps pid = Node pid (ps IntMap.! pid) []

-- Interior node with a fresh ID from the FwdM counter
type FwdM = State Int

mkNode :: Double -> [(Node, Double)] -> FwdM Node
mkNode val ch = do { i <- get; modify (+1); return (Node i val ch) }

-- Primitive operations (forward value + local gradients stored in node)
addN, mulN :: Node -> Node -> FwdM Node
addN a b = mkNode (nodeVal a + nodeVal b) [(a, 1), (b, 1)]
mulN a b = mkNode (nodeVal a * nodeVal b) [(a, nodeVal b), (b, nodeVal a)]

powN :: Node -> Double -> FwdM Node
powN a e = mkNode (nodeVal a ** e) [(a, e * nodeVal a ** (e-1))]

logN, expN, reluN :: Node -> FwdM Node
logN  a = mkNode (log (nodeVal a)) [(a, 1 / nodeVal a)]
expN  a = let ea = exp (nodeVal a) in mkNode ea [(a, ea)]
reluN a = let va = nodeVal a in mkNode (max 0 va) [(a, if va > 0 then 1 else 0)]

-- Derived operations (fused into one node each for fewer allocations)
negN   :: Node -> FwdM Node
negN   a   = mkNode (-(nodeVal a)) [(a, -1)]
subN   :: Node -> Node -> FwdM Node
subN   a b = mkNode (nodeVal a - nodeVal b) [(a, 1), (b, -1)]
divN   :: Node -> Node -> FwdM Node
divN   a b = let va = nodeVal a; vb = nodeVal b
             in  mkNode (va / vb) [(a, 1/vb), (b, -(va/(vb*vb)))]
addScN :: Node -> Double -> FwdM Node
addScN a s = mkNode (nodeVal a + s) [(a, 1)]
mulScN :: Node -> Double -> FwdM Node
mulScN a s = mkNode (nodeVal a * s) [(a, s)]

sumNs :: [Node] -> FwdM Node
sumNs []     = mkNode 0 []
sumNs [x]    = return x
sumNs (x:xs) = foldM addN x xs

dotN :: [Node] -> [Node] -> FwdM Node
dotN xs ys = zipWithM mulN xs ys >>= sumNs

-- Toposort (pure, no IO): DFS with IntSet for visited; prepend after children
-- gives [root, …, leaves] — the correct order for one-pass gradient propagation.
buildTopo :: Node -> [Node]
buildTopo root = snd $ go root (IntSet.empty, [])
  where
    go node st@(vis, topo)
      | IntSet.member (nodeId node) vis = st
      | otherwise =
          let st1        = (IntSet.insert (nodeId node) vis, topo)
              st2        = foldl' (flip go) st1 (map fst (nodeChildren node))
              (vis2, t2) = st2
          in  (vis2, node : t2)

-- Reverse-mode pass: pure, O(N) over the graph
backward :: Node -> GradMap
backward root =
  foldl' propagate (IntMap.singleton (nodeId root) 1.0) (buildTopo root)
  where
    propagate grads node =
      let g = IntMap.findWithDefault 0 (nodeId node) grads
      in  foldl' (\gm (child, lg) ->
            IntMap.insertWith (+) (nodeId child) (lg * g) gm)
          grads (nodeChildren node)

--------------------------------------------------------------------------------
-- Hyperparameters
--------------------------------------------------------------------------------

nLayer, nEmbd, blockSize, nHead, headDim :: Int
nLayer    = 1
nEmbd     = 16
blockSize = 16
nHead     = 4
headDim   = nEmbd `div` nHead

--------------------------------------------------------------------------------
-- State dict: maps weight names to [[ParamId]] — pure, no runtime values
--------------------------------------------------------------------------------

type Matrix    = [[ParamId]]
type StateDict = Map String Matrix
type Params    = IntMap Double

buildStateDict :: Int -> (StateDict, Int)
buildStateDict vocabSz = (Map.fromList entries, totalParams)
  where
    specs =
      [ ("wte",     vocabSz,   nEmbd)
      , ("wpe",     blockSize, nEmbd)
      , ("lm_head", vocabSz,   nEmbd)
      ] ++ concatMap layerSpecs [0 .. nLayer - 1]

    layerSpecs i =
      let lk k = "layer" ++ show i ++ "." ++ k
      in  [ (lk "attn_wq", nEmbd,     nEmbd)
          , (lk "attn_wk", nEmbd,     nEmbd)
          , (lk "attn_wv", nEmbd,     nEmbd)
          , (lk "attn_wo", nEmbd,     nEmbd)
          , (lk "mlp_fc1", 4 * nEmbd, nEmbd)
          , (lk "mlp_fc2", nEmbd,     4 * nEmbd) ]

    sizes       = map (\(_, r, c) -> r * c) specs
    offsets     = scanl' (+) 0 sizes
    totalParams = last offsets

    entries = map (\((name, nout, nin), off) ->
        (name, [[off + r * nin + c | c <- [0 .. nin-1]] | r <- [0 .. nout-1]]))
      (zip specs offsets)

initParams :: Int -> IO Params
initParams n = fmap (IntMap.fromList . zip [0..]) (replicateM n (gauss 0.08))

--------------------------------------------------------------------------------
-- Neural network layers — all pure (in FwdM = State Int)
--
-- Shared intermediate nodes (scale, totalInv) are bound once via <-
-- and reused, so they appear as a single child in multiple parent nodes.
-- buildTopo visits each exactly once, giving O(N) backward.
--------------------------------------------------------------------------------

type KVCache = [[[Node]]]

emptyKV :: KVCache
emptyKV = replicate nLayer []

linearP :: Params -> Matrix -> [Node] -> FwdM [Node]
linearP ps w x = mapM (\row -> dotN x (map (paramN ps) row)) w

rmsnormN :: [Node] -> FwdM [Node]
rmsnormN x = do
  squares <- mapM (\xi -> mulN xi xi) x
  sqSum   <- sumNs squares
  ms      <- mulScN sqSum (1 / fromIntegral (length x))
  msEps   <- addScN ms 1e-5
  scale   <- powN msEps (-0.5)          -- one shared node
  mapM (`mulN` scale) x                 -- reused across all outputs

softmaxN :: [Node] -> FwdM [Node]
softmaxN logits = do
  let maxD = maximum (map nodeVal logits)
  exps     <- mapM (\v -> addScN v (-maxD) >>= expN) logits
  total    <- sumNs exps
  totalInv <- powN total (-1)           -- one shared node
  mapM (`mulN` totalInv) exps           -- reused across all outputs

softmaxPlain :: Double -> [Double] -> [Double]
softmaxPlain temp xs =
  let scaled = map (/ temp) xs
      m      = maximum scaled
      es     = map (\x -> exp (x - m)) scaled
      tot    = sum es
  in  map (/ tot) es

gptStep :: StateDict -> Params -> KVCache -> KVCache -> Int -> Int
        -> FwdM ([Node], KVCache, KVCache)
gptStep sd ps ks vs tokenId posId = do
  let tokEmb = map (paramN ps) ((sd Map.! "wte") !! tokenId)
      posEmb = map (paramN ps) ((sd Map.! "wpe") !! posId)
  x0 <- zipWithM addN tokEmb posEmb
  x1 <- rmsnormN x0
  (xf, ks', vs') <- foldM (tfBlock sd ps) (x1, ks, vs) [0 .. nLayer - 1]
  logits <- linearP ps (sd Map.! "lm_head") xf
  return (logits, ks', vs')

tfBlock :: StateDict -> Params
        -> ([Node], KVCache, KVCache) -> Int
        -> FwdM ([Node], KVCache, KVCache)
tfBlock sd ps (x, ks, vs) li = do
  let pre = "layer" ++ show li ++ "."
      slc s l = take l . drop s
      sqHD    = sqrt (fromIntegral headDim) :: Double

  -- Multi-head self-attention
  let xResid = x
  xN <- rmsnormN x
  q  <- linearP ps (sd Map.! (pre ++ "attn_wq")) xN
  k  <- linearP ps (sd Map.! (pre ++ "attn_wk")) xN
  v  <- linearP ps (sd Map.! (pre ++ "attn_wv")) xN
  let ks'  = take li ks ++ [(ks !! li) ++ [k]] ++ drop (li+1) ks
      vs'  = take li vs ++ [(vs !! li) ++ [v]] ++ drop (li+1) vs
      allK = ks' !! li
      allV = vs' !! li

  headOuts <- forM [0 .. nHead - 1] $ \h -> do
    let hs  = h * headDim
        qH  = slc hs headDim q
        kH  = map (slc hs headDim) allK
        vH  = map (slc hs headDim) allV
    aLogits <- forM kH $ \kT -> dotN qH kT >>= (`mulScN` (1/sqHD))
    aWts    <- softmaxN aLogits
    forM [0 .. headDim - 1] $ \j ->
      zipWithM mulN aWts (map (!! j) vH) >>= sumNs

  xAttnO <- linearP ps (sd Map.! (pre ++ "attn_wo")) (concat headOuts)
  x'     <- zipWithM addN xAttnO xResid

  -- Feed-forward MLP
  let xResid2 = x'
  xN2   <- rmsnormN x'
  xMlp  <- linearP ps (sd Map.! (pre ++ "mlp_fc1")) xN2
  xMlpR <- mapM reluN xMlp
  xMlpO <- linearP ps (sd Map.! (pre ++ "mlp_fc2")) xMlpR
  x''   <- zipWithM addN xMlpO xResid2
  return (x'', ks', vs')

--------------------------------------------------------------------------------
-- Loss computation — pure (FwdM)
--------------------------------------------------------------------------------

computeLoss :: StateDict -> Params -> [Int] -> Int -> FwdM Node
computeLoss sd ps tokens n = do
  (losses, _) <- foldM step ([], (emptyKV, emptyKV)) [0 .. n-1]
  lossSum <- sumNs losses
  mulScN lossSum (1 / fromIntegral n)
  where
    step (acc, (ks, vs)) posId = do
      let tokenId  = tokens !! posId
          targetId = tokens !! (posId + 1)
      (logits, ks', vs') <- gptStep sd ps ks vs tokenId posId
      probs <- softmaxN logits
      loss  <- logN (probs !! targetId) >>= negN
      return (loss : acc, (ks', vs'))

--------------------------------------------------------------------------------
-- Adam optimizer — pure
--------------------------------------------------------------------------------

type AdamState = IntMap (Double, Double)   -- paramId → (m, v)

adamUpdate :: Double -> Int -> GradMap -> Params -> AdamState
           -> (Params, AdamState)
adamUpdate lrT t grads ps adam =
  -- intersect with ps to skip interior-node gradients (ids ≥ numParams)
  IntMap.foldlWithKey' step (ps, adam) (IntMap.intersection grads ps)
  where
    step (ps', adam') pid g =
      let (m, v) = IntMap.findWithDefault (0, 0) pid adam'
          m'     = 0.85 * m + 0.15 * g
          v'     = 0.99 * v + 0.01 * g * g
          mHat   = m' / (1 - 0.85 ^ (t+1))
          vHat   = v' / (1 - 0.99 ^ (t+1))
          delta  = lrT * mHat / (sqrt vHat + 1e-8)
      in  ( IntMap.insert pid (ps' IntMap.! pid - delta) ps'
          , IntMap.insert pid (m', v') adam' )

--------------------------------------------------------------------------------
-- Helpers
--------------------------------------------------------------------------------

padL :: Int -> Int -> String
padL w n = let s = show n in replicate (w - length s) ' ' ++ s

showF4 :: Double -> String
showF4 x = (printf "%.4f" x :: String)

--------------------------------------------------------------------------------
-- Main
--------------------------------------------------------------------------------

main :: IO ()
main = do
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

  let (sd, numParams) = buildStateDict vocabSz
  ps0 <- initParams numParams
  putStrLn $ "num params: " ++ show numParams

  -- Training: IO only for printing.
  -- computeLoss / backward / adamUpdate are all pure.
  -- Interior node IDs start at numParams to avoid collision with param IDs.
  let trainStep (ps, adam) i = do
        let doc    = docs !! (i `mod` length docs)
            tokens = [bos] ++ map charToTok doc ++ [bos]
            n      = min blockSize (length tokens - 1)
            lrT    = 0.01 * (1 - fromIntegral i / 1000)
            loss   = evalState (computeLoss sd ps tokens n) numParams
            grads  = backward loss
            (ps', adam') = adamUpdate lrT i grads ps adam
        putStr $ "\rstep " ++ padL 4 (i+1) ++ " / 1000 | loss " ++ showF4 (nodeVal loss)
        hFlush stdout
        return (ps', adam')

  (psFinal, _) <- foldM trainStep (ps0, IntMap.empty) [0 .. 999]
  putStrLn ""

  -- Inference: forward pass is pure; IO only for sampling
  putStrLn "--- inference (new, hallucinated names) ---"
  let generate ks vs tid posId acc
        | posId >= blockSize = return (reverse acc)
        | otherwise =
            let (logits, ks', vs') = evalState (gptStep sd psFinal ks vs tid posId) numParams
                probs = softmaxPlain 0.5 (map nodeVal logits)
            in  weightedSample probs >>= \next ->
                  if next == bos then return (reverse acc)
                  else generate ks' vs' next (posId+1) (tokToChar next : acc)
  forM_ [1 .. 20] $ \i -> do
    sample <- generate emptyKV emptyKV bos 0 []
    putStrLn $ "sample " ++ padL 2 i ++ ": " ++ sample
