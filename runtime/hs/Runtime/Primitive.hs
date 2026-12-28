{-# LANGUAGE DeriveAnyClass #-}
-- | Total meanings of arithmetic on arbitrary boundary trees.
module Runtime.Primitive (Prim(..), allPrims, primName, primVal, primOp) where

import Data.Binary (Binary)
import GHC.Generics (Generic)
import Numeric.Natural (Natural)
import Runtime.Value

data Prim = PAdd | PMonus | PMul | PLt | PEq | PDivmod
  deriving (Eq, Ord, Show, Enum, Bounded, Generic, Binary)

allPrims :: [Prim]
allPrims = [minBound .. maxBound]

primName :: Prim -> String
primName p = case p of
  PAdd -> "add"; PMonus -> "monus"; PMul -> "mul"
  PLt -> "lt"; PEq -> "eq"; PDivmod -> "divmod"

primVal :: Prim -> Val -> Val
primVal p x = primOp p (fstV x) (sndV x)

-- | The same meanings with the two operands apart, so a caller that
-- has them need not build the pair.
primOp :: Prim -> Val -> Val -> Val
primOp p = case p of
  PAdd    -> \a b -> consZeros (spineLen b) a
  PMonus  -> \a b -> dropSpine (spineLen b) a
  PMul    -> \a b -> N (spineLen a * spineLen b)
  PLt     -> \a b -> N (if spineLen a < spineLen b then 1 else 0)
  PEq     -> \a b -> N (if spineLen a == spineLen b then 1 else 0)
  PDivmod -> \a b ->
    if isZero b then pairV zeroV a
    else let lb = spineLen b
             q = spineLen a `div` lb
         in pairV (N q) (dropSpine (q * lb) a)

consZeros :: Natural -> Val -> Val
consZeros k (N m) = N (m + k)
consZeros 0 v     = v
consZeros k v     = consZeros (k - 1) (P (N 0) v)

dropSpine :: Natural -> Val -> Val
dropSpine k (N m)   = N (if m > k then m - k else 0)
dropSpine 0 v       = v
dropSpine k (P _ b) = dropSpine (k - 1) b
