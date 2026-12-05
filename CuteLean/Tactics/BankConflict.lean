/-
  CuteLean.Tactics.BankConflict
  =============================
  Automated Lean 4 proof tactic `prove_bank_conflict_free` with:
  1. Symbolic outer-offset modular lifting (`bankConflictFree_swizzled_add_aligned`,
     `bankConflictFree_add_aligned`, and `bankConflictFree_add_word_aligned`)
     using AST decomposition (`lambdaTelescope`, automatic `+` reassociation) and
     `omega`/`decide` side-condition discharge.
  2. Fast (`< 5 ms`) executable counterexample pre-check reporting the exact
     `(phase, phaseWay, lane1, lane2, bank, byteAddr1, byteAddr2, wordAddr1, wordAddr2)`
     witness on failure.
  3. Pure kernel-checked proof closure via `decide` (zero `native_decide`, zero
     compiler trust gap — `#print axioms` stays strictly within `{propext, Classical.choice, Quot.sound}`).
-/

import Lean
import CuteLean.Hardware.BankModel

namespace CuteLean.Tactics

open Lean Meta Elab Tactic
open CuteLean.Hardware

/-- Executable helper to search for a conflict across a 1-ary (`Fin n`) family of layouts. -/
def findConflictInFinFamily (n : Nat) (w : AccessWidth) (addrFamily : Fin n → Fin 32 → Nat) :
    Option (Nat × BankConflictWitness) :=
  (List.finRange n).findSome? fun i =>
    (findFirstConflict w (addrFamily i)).map (fun wit => (i.val, wit))

/-- Executable helper to search for a conflict across a 2-ary (`Fin n → Fin m`) family of layouts. -/
def findConflictInFinFamily2 (n m : Nat) (w : AccessWidth)
    (addrFamily : Fin n → Fin m → Fin 32 → Nat) :
    Option (Nat × Nat × BankConflictWitness) :=
  (List.finRange n).findSome? fun i =>
    (List.finRange m).findSome? fun j =>
      (findFirstConflict w (addrFamily i j)).map (fun wit => (i.val, j.val, wit))

private unsafe def evalOptionWitnessUnsafe (e : Expr) : MetaM (Option BankConflictWitness) :=
  Meta.evalExpr (Option BankConflictWitness)
    (mkApp (mkConst ``Option [Level.zero]) (mkConst ``BankConflictWitness)) e

@[implemented_by evalOptionWitnessUnsafe]
private opaque evalOptionWitness (e : Expr) : MetaM (Option BankConflictWitness)

private unsafe def evalFinWitnessUnsafe (e : Expr) : MetaM (Option (Nat × BankConflictWitness)) :=
  Meta.evalExpr (Option (Nat × BankConflictWitness))
    (mkApp (mkConst ``Option [Level.zero])
      (mkApp2 (mkConst ``Prod [Level.zero, Level.zero]) (mkConst ``Nat) (mkConst ``BankConflictWitness))) e

@[implemented_by evalFinWitnessUnsafe]
private opaque evalFinWitness (e : Expr) : MetaM (Option (Nat × BankConflictWitness))

private unsafe def evalFin2WitnessUnsafe (e : Expr) : MetaM (Option (Nat × Nat × BankConflictWitness)) :=
  Meta.evalExpr (Option (Nat × Nat × BankConflictWitness))
    (mkApp (mkConst ``Option [Level.zero])
      (mkApp2 (mkConst ``Prod [Level.zero, Level.zero]) (mkConst ``Nat)
        (mkApp2 (mkConst ``Prod [Level.zero, Level.zero]) (mkConst ``Nat) (mkConst ``BankConflictWitness)))) e

@[implemented_by evalFin2WitnessUnsafe]
private opaque evalFin2Witness (e : Expr) : MetaM (Option (Nat × Nat × BankConflictWitness))

/-- Run a fast executable counterexample check on a closed goal of shape
    `BankConflictFree w addr`, `∀ i : Fin n, BankConflictFree w (addr i)`, or
    `∀ i : Fin n, ∀ j : Fin m, BankConflictFree w (addr i j)`.
    Throws a rich diagnostic tactic error immediately if a bank conflict exists. -/
private def checkCounterexample (goalType : Expr) : MetaM Unit := do
  let goalType ← instantiateMVars goalType
  if goalType.hasFVar || goalType.hasMVar then
    return ()
  -- Case 0: direct `BankConflictFree w addr`
  if goalType.isAppOfArity ``BankConflictFree 2 then
    let w := goalType.appFn!.appArg!
    let addr := goalType.appArg!
    let checkExpr := mkApp2 (mkConst ``findFirstConflict) w addr
    if let some wit ← evalOptionWitness checkExpr then
      throwError "prove_bank_conflict_free failed: bank conflict detected!\n  {wit}"
    return ()
  -- Case 1: `∀ (x : Fin n), BankConflictFree w (addr x)`
  if let .forallE xName xTy body xBi := goalType then
    let xTy ← whnf xTy
    if xTy.isAppOfArity ``Fin 1 then
      let nExpr := xTy.appArg!
      if body.isAppOfArity ``BankConflictFree 2 && !body.appFn!.appArg!.hasLooseBVars then
        let w := body.appFn!.appArg!
        let addrFam := Expr.lam xName xTy body.appArg! xBi
        let checkExpr := mkApp3 (mkConst ``findConflictInFinFamily) nExpr w addrFam
        if let some (idx, wit) ← evalFinWitness checkExpr then
          throwError "prove_bank_conflict_free failed at parameter {xName} = {idx}: bank conflict detected!\n  {wit}"
        return ()
      -- Case 2: `∀ (x : Fin n) (y : Fin m), BankConflictFree w (addr x y)`
      if let .forallE yName yTy body2 yBi := body then
        if !yTy.hasLooseBVars then
          let yTy ← whnf yTy
          if yTy.isAppOfArity ``Fin 1 then
            let mExpr := yTy.appArg!
            if body2.isAppOfArity ``BankConflictFree 2 && !body2.appFn!.appArg!.hasLooseBVars then
              let w := body2.appFn!.appArg!
              let addrFam := Expr.lam xName xTy (Expr.lam yName yTy body2.appArg! yBi) xBi
              let checkExpr := mkApp4 (mkConst ``findConflictInFinFamily2) nExpr mExpr w addrFam
              if let some (i, j, wit) ← evalFin2Witness checkExpr then
                throwError "prove_bank_conflict_free failed at ({xName} = {i}, {yName} = {j}): bank conflict detected!\n  {wit}"
              return ()

/-- Reduce any closed `Swizzle.spanSize sw` subexpression in the main goal to its concrete
    `OfNat.ofNat` `Nat` numeral via definitional equality (`rfl`), so `omega` recognizes it. -/
private def reduceSwizzleSpans : TacticM Unit := do
  let mvarId ← getMainGoal
  mvarId.withContext do
    let tgt ← instantiateMVars (← mvarId.getType)
    let tgt' ← Meta.transform tgt (pre := fun e => do
      if e.isAppOfArity ``CuteLean.Swizzle.spanSize 1 && !e.hasFVar && !e.hasMVar then
        let val ← Meta.whnf e
        let num := match val.rawNatLit? with | some n => mkNatLit n | none => val
        return .done num
      return .continue)
    let mvarId' ← mvarId.change tgt'
    replaceMainGoal [mvarId']

/-- Flatten a left/right-associated sum of `Nat`s into its summands. -/
private partial def flattenNatAdd (e : Expr) : List Expr :=
  if e.isAppOfArity ``HAdd.hAdd 6 then
    flattenNatAdd e.appFn!.appArg! ++ flattenNatAdd e.appArg!
  else
    [e]

/-- Rebuild a right-associated sum of `Nat`s from a non-empty list. -/
private def mkNatAddChain : List Expr → MetaM Expr
  | [] => return mkNatLit 0
  | [x] => return x
  | x :: xs => do
    let rest ← mkNatAddChain xs
    mkAppM ``HAdd.hAdd #[x, rest]

/-- Check whether `e` is a `Nat` sum whose leading summand does NOT reference `laneFVar`. -/
private def splitLeadingBase (laneFVar : FVarId) (body : Expr) : MetaM (Option (Expr × Expr)) := do
  let terms := flattenNatAdd body
  match terms with
  | t0 :: t1 :: rest =>
    if !t0.containsFVar laneFVar then
      let inner ← mkNatAddChain (t1 :: rest)
      return some (t0, inner)
    else
      return none
  | _ => return none

/-- Check whether `e` is a `Nat` sum whose trailing summand does NOT reference `laneFVar`. -/
private def splitTrailingShift (laneFVar : FVarId) (body : Expr) : MetaM (Option (Expr × Expr)) := do
  let terms := flattenNatAdd body
  if terms.length < 2 then return none
  let last := terms.getLast!
  let init := terms.dropLast
  if !last.containsFVar laneFVar then
    let inner ← mkNatAddChain init
    return some (inner, last)
  else
    return none

/-- Attempt to strip a symbolic aligned outer offset via `bankConflictFree_swizzled_add_aligned`,
    `bankConflictFree_add_aligned`, or `bankConflictFree_add_word_aligned`, using `lambdaTelescope`
    and direct AST decomposition (handling arbitrary `+` association automatically). -/
private def tryLiftModular : TacticM Unit := do
  let mvarId ← getMainGoal
  let tgt ← mvarId.withContext do instantiateMVars (← mvarId.getType)
  if !tgt.isAppOfArity ``BankConflictFree 2 then return ()
  let w := tgt.appFn!.appArg!
  let addrFn := tgt.appArg!

  let decomposed ← mvarId.withContext do
    Meta.lambdaTelescope addrFn fun xs body => do
      if xs.size != 1 then return none
      let lFVar := xs[0]!
      let lId := lFVar.fvarId!
      -- Pattern 1: `fun l => sw.applyNat (base + inner l)`
      if body.isAppOfArity ``CuteLean.Swizzle.applyNat 2 then
        let sw := body.appFn!.appArg!
        let arg := body.appArg!
        if !sw.containsFVar lId then
          if let some (base, innerBody) ← splitLeadingBase lId arg then
            let innerFn ← mkLambdaFVars #[lFVar] innerBody
            let rhsBody := mkApp2 (mkConst ``CuteLean.Swizzle.applyNat) sw (← mkAppM ``HAdd.hAdd #[base, innerBody])
            let rhsFn ← mkLambdaFVars #[lFVar] rhsBody
            let boundTy ← mkForallFVars #[lFVar] (← mkAppM ``LT.lt #[innerBody, mkApp (mkConst ``CuteLean.Swizzle.spanSize) sw])
            let reducedFn ← mkLambdaFVars #[lFVar] (mkApp2 (mkConst ``CuteLean.Swizzle.applyNat) sw innerBody)
            return some (Sum.inl (sw, base, innerFn, rhsFn, boundTy, reducedFn))
      -- Pattern 2: `fun l => base + inner l` (128B-aligned symbolic base)
      if let some (base, innerBody) ← splitLeadingBase lId body then
        let innerFn ← mkLambdaFVars #[lFVar] innerBody
        let rhsFn ← mkLambdaFVars #[lFVar] (← mkAppM ``HAdd.hAdd #[base, innerBody])
        return some (Sum.inr (Sum.inl (base, innerFn, rhsFn)))
      -- Pattern 3: `fun l => inner l + shift` (4B-aligned symbolic shift)
      if let some (innerBody, shift) ← splitTrailingShift lId body then
        let innerFn ← mkLambdaFVars #[lFVar] innerBody
        let rhsFn ← mkLambdaFVars #[lFVar] (← mkAppM ``HAdd.hAdd #[innerBody, shift])
        return some (Sum.inr (Sum.inr (shift, innerFn, rhsFn)))
      return none

  match decomposed with
  | none => return ()
  | some (Sum.inl (sw, base, innerFn, rhsFn, boundTy, reducedFn)) =>
    let saved ← saveState
    try
      let mEq ← mvarId.withContext do mkFreshExprSyntheticOpaqueMVar (← mkEq addrFn rhsFn)
      setGoals [mEq.mvarId!]
      evalTactic (← `(tactic| funext _l; apply congrArg; omega))
      let mWin ← mvarId.withContext do
        mkFreshExprSyntheticOpaqueMVar (← mkAppM ``LE.le #[mkNatLit 7, mkApp (mkConst ``CuteLean.Swizzle.windowBits) sw])
      setGoals [mWin.mvarId!]
      evalTactic (← `(tactic| decide))
      let mAlign ← mvarId.withContext do
        mkFreshExprSyntheticOpaqueMVar (← mkEq (← mkAppM ``HMod.hMod #[base, mkApp (mkConst ``CuteLean.Swizzle.spanSize) sw]) (mkNatLit 0))
      setGoals [mAlign.mvarId!]
      reduceSwizzleSpans
      evalTactic (← `(tactic| omega))
      let mBound ← mvarId.withContext do mkFreshExprSyntheticOpaqueMVar boundTy
      setGoals [mBound.mvarId!]
      reduceSwizzleSpans
      evalTactic (← `(tactic| intro _l; first | omega | decide))
      let mMain ← mvarId.withContext do
        mkFreshExprSyntheticOpaqueMVar (mkApp2 (mkConst ``BankConflictFree) w reducedFn)
      let iffProof := mkAppN (mkConst ``CuteLean.Hardware.bankConflictFree_swizzled_add_aligned)
        #[w, sw, base, innerFn, ← instantiateMVars mWin, ← instantiateMVars mAlign, ← instantiateMVars mBound]
      let finalProof ← mvarId.withContext do
        let rhsProof ← mkAppM ``Iff.mpr #[iffProof, mMain]
        mkEqMPR (← mkCongrArg (mkApp (mkConst ``BankConflictFree) w) (← instantiateMVars mEq)) rhsProof
      mvarId.assign finalProof
      setGoals [mMain.mvarId!]
      return ()
    catch _ => restoreState saved
  | some (Sum.inr (Sum.inl (base, innerFn, rhsFn))) =>
    let saved ← saveState
    try
      let mEq ← mvarId.withContext do mkFreshExprSyntheticOpaqueMVar (← mkEq addrFn rhsFn)
      setGoals [mEq.mvarId!]
      evalTactic (← `(tactic| funext _l; omega))
      let mAlign ← mvarId.withContext do
        mkFreshExprSyntheticOpaqueMVar (← mkEq (← mkAppM ``HMod.hMod #[base, mkConst ``CuteLean.Hardware.bankCycleBytes]) (mkNatLit 0))
      setGoals [mAlign.mvarId!]
      evalTactic (← `(tactic| first | omega | (simp only [CuteLean.Hardware.bankCycleBytes]; omega)))
      let mMain ← mvarId.withContext do
        mkFreshExprSyntheticOpaqueMVar (mkApp2 (mkConst ``BankConflictFree) w innerFn)
      let iffProof := mkAppN (mkConst ``CuteLean.Hardware.bankConflictFree_add_aligned)
        #[w, base, innerFn, ← instantiateMVars mAlign]
      let finalProof ← mvarId.withContext do
        let rhsProof ← mkAppM ``Iff.mpr #[iffProof, mMain]
        mkEqMPR (← mkCongrArg (mkApp (mkConst ``BankConflictFree) w) (← instantiateMVars mEq)) rhsProof
      mvarId.assign finalProof
      setGoals [mMain.mvarId!]
      return ()
    catch _ => restoreState saved
  | some (Sum.inr (Sum.inr (shift, innerFn, rhsFn))) =>
    let saved ← saveState
    try
      let mEq ← mvarId.withContext do mkFreshExprSyntheticOpaqueMVar (← mkEq addrFn rhsFn)
      setGoals [mEq.mvarId!]
      evalTactic (← `(tactic| funext _l; omega))
      let mShift ← mvarId.withContext do
        mkFreshExprSyntheticOpaqueMVar (← mkEq (← mkAppM ``HMod.hMod #[shift, mkConst ``CuteLean.Hardware.bankWidthBytes]) (mkNatLit 0))
      setGoals [mShift.mvarId!]
      evalTactic (← `(tactic| first | omega | (simp only [CuteLean.Hardware.bankWidthBytes]; omega)))
      let mMain ← mvarId.withContext do
        mkFreshExprSyntheticOpaqueMVar (mkApp2 (mkConst ``BankConflictFree) w innerFn)
      let iffProof := mkAppN (mkConst ``CuteLean.Hardware.bankConflictFree_add_word_aligned)
        #[w, shift, innerFn, ← instantiateMVars mShift]
      let finalProof ← mvarId.withContext do
        let rhsProof ← mkAppM ``Iff.mpr #[iffProof, mMain]
        mkEqMPR (← mkCongrArg (mkApp (mkConst ``BankConflictFree) w) (← instantiateMVars mEq)) rhsProof
      mvarId.assign finalProof
      setGoals [mMain.mvarId!]
      return ()
    catch _ => restoreState saved

/-- Revert any `Fin n` local variables that still occur in the target so `decide` can close
    a closed `∀ (_ : Fin n), BankConflictFree ...` goal cleanly. -/
private def revertFinFVars : TacticM Unit := do
  let mvarId ← getMainGoal
  mvarId.withContext do
    let tgt ← instantiateMVars (← mvarId.getType)
    let lctx ← getLCtx
    let mut toRevert : Array FVarId := #[]
    for decl in lctx do
      if decl.isImplementationDetail then continue
      if tgt.containsFVar decl.fvarId then
        let ty ← whnf decl.type
        if ty.isAppOfArity ``Fin 1 then
          toRevert := toRevert.push decl.fvarId
    if !toRevert.isEmpty then
      let (_, mvarId') ← mvarId.revert toRevert
      replaceMainGoal [mvarId']

/-- Automated tactic proving shared-memory bank-conflict freedom (`BankConflictFree`).
    1. Normalizes and lifts aligned symbolic outer offsets (`M, N, K`, stage offsets, word shifts) via `omega`.
    2. Runs a fast (`< 5 ms`) executable conflict check and emits a concrete `(phase, lane1, lane2, bank)`
       counterexample if any conflict exists.
    3. Discharges the reduced finite goal purely in the Lean kernel (`decide`, zero `native_decide`). -/
elab "prove_bank_conflict_free" : tactic => do
  evalTactic (← `(tactic| intros))
  try evalTactic (← `(tactic| dsimp only)) catch _ => pure ()
  tryLiftModular
  revertFinFVars
  let tgt ← (← getMainGoal).withContext do
    instantiateMVars (← (← getMainGoal).getType)
  checkCounterexample tgt
  evalTactic (← `(tactic| decide))

end CuteLean.Tactics
