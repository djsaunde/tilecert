import Std.Data.HashSet

/-!
  Shared string, JSON, DWARF-quote, and certificate-identifier helpers across
  `PtxIsa`, `AmdIsa`, `Ttgir`, and `TileCertCLI`.
-/

namespace TileCert.Isa

@[inline] def trimStr (s : String) : String := s.trimAscii.toString

def jsonEscape (s : String) : String :=
  s.foldl (fun acc c =>
    match c with
    | '"'  => acc ++ "\\\""
    | '\\' => acc ++ "\\\\"
    | '\n' => acc ++ "\\n"
    | '\r' => acc ++ "\\r"
    | '\t' => acc ++ "\\t"
    | _    => acc.push c) ""

@[inline] def jsonStr (s : String) : String := "\"" ++ jsonEscape s ++ "\""

def extractQuotedStrings (s : String) : List String := Id.run do
  let cs := s.toList.toArray
  let mut out : Array String := #[]
  let mut i := 0
  while i < cs.size do
    if cs[i]! == '"' then
      i := i + 1
      let mut buf : Array Char := #[]
      while i < cs.size && cs[i]! != '"' do
        if cs[i]! == '\\' && i + 1 < cs.size then
          buf := buf.push cs[i + 1]!
          i := i + 2
        else
          buf := buf.push cs[i]!
          i := i + 1
      if i < cs.size && cs[i]! == '"' then
        i := i + 1
      out := out.push (String.ofList buf.toList)
    else
      i := i + 1
  return out.toList

def sanitizeIdent (s : String) (fallback : String := "kernel") (maxLen : Nat := 48) : String :=
  let cs := s.toList.map (fun c => if c.isAlphanum || c == '_' then c else '_')
  let base := String.ofList (cs.take maxLen)
  if base.isEmpty then fallback else base

def freshAssumeId (u : Std.HashSet String) (raw : String) : String × Std.HashSet String := Id.run do
  let cs := (raw.toList.map fun c => if c.isAlphanum || c == '_' then c else '_').dropWhile (· == '_')
  let base := let b := String.ofList (cs.take 40); if b.isEmpty then "arg" else b
  if !u.contains base then return (base, u.insert base)
  let mut k := 2
  while u.contains s!"{base}_{k}" do k := k + 1
  let nm := s!"{base}_{k}"
  return (nm, u.insert nm)

def fmtUserAssumeBinders (constAssumes alignedAssumes : List (String × Nat)) : String := Id.run do
  let mut used : Std.HashSet String := {}
  let mut out := ""
  for (nm, v) in constAssumes do
    let (id, u') := freshAssumeId used nm; used := u'
    out := out ++ s!" (assume_{id} : Nat) (_h_assume_{id} : assume_{id} = {v})"
  for (nm, al) in alignedAssumes do
    let (id, u') := freshAssumeId used nm; used := u'
    out := out ++ s!" (assume_{id} : Nat) (_h_assume_{id} : assume_{id} % {al} = 0)"
  return out

/-- Heuristic identifying framework/compiler/system library source paths so DWARF inline
    chains can surface the innermost user callsite rather than internal library helpers
    (e.g., `triton/language/standard.py` or `/usr/local/cuda/include/...`). -/
def isLibraryOrHeaderPath (path : String) : Bool :=
  let has (sub : String) : Bool := (path.splitOn sub).length > 1
  has "/triton/language/" ||
  has "/triton/experimental/gluon/language/" ||
  has "/triton/runtime/" ||
  has "/cuda/include/" ||
  has "/targets/x86_64-linux/include/" ||
  has "/targets/sbsa-linux/include/" ||
  has "/cutlass/include/" ||
  has "/include/hip/" ||
  has "/include/rocprim/" ||
  has "/include/cub/" ||
  has "/include/thrust/" ||
  has "/include/c++/" ||
  has "device_atomic_functions.hpp" ||
  has "sm_32_atomic_functions.hpp" ||
  path.startsWith "/usr/include/" ||
  path.startsWith "/usr/local/cuda/include/" ||
  path.startsWith "/opt/rocm/include/" ||
  path.startsWith "triton/language/" ||
  path.startsWith "triton/experimental/gluon/language/"

/-- True for vendor-library mangled kernel symbols (CUB, Thrust, libcu++, hipCUB, rocPRIM)
    that can be excluded with `--first-party-only`. -/
def isVendorMangledKernel (name : String) : Bool :=
  let has (sub : String) : Bool := (name.splitOn sub).length > 1
  has "_ZN3cub" || has "_ZN6thrust" || has "_ZN4cuda" ||
  has "_ZN6hipcub" || has "_ZN7rocprim" || has "_ZN14at_cuda_detail3cub"

/-- Deterministic bounded-worker parallel map over an array using `Task.spawn`.
    Preserves exact input order and falls back to sequential `Array.map` for small arrays. -/
def parallelMapChunked {α β : Type} (xs : Array α) (f : α → β) (maxWorkers : Nat := 4) : Array β :=
  if xs.size < 4 || maxWorkers ≤ 1 then
    xs.map f
  else Id.run do
    let nw := min maxWorkers xs.size
    let chunkSize := (xs.size + nw - 1) / nw
    let mut tasks : Array (Task (Array β)) := #[]
    let mut start := 0
    while start < xs.size do
      let stop := min xs.size (start + chunkSize)
      let slice := xs.extract start stop
      tasks := tasks.push (Task.spawn (prio := .dedicated) fun _ => slice.map f)
      start := stop
    let mut out : Array β := Array.mkEmpty xs.size
    for t in tasks do
      out := out ++ t.get
    return out

end TileCert.Isa
