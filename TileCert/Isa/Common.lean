import Std.Data.HashSet

/-!
  Shared string, JSON, DWARF-quote, and certificate-identifier helpers across
  `PtxIsa`, `AmdIsa`, `Ttgir`, and `TileCertCLI`.
-/

namespace TileCert.Isa

@[inline] def trimStr (s : String) : String := s.trimAscii.toString

@[inline] def isAsciiWs (b : UInt8) : Bool :=
  b == 32 || b == 9 || b == 10 || b == 13 || b == 11 || b == 12

@[inline] def fastByteAt (s : String) (i : Nat) : UInt8 :=
  if h : (⟨i⟩ : String.Pos.Raw) < s.rawEndPos then s.getUTF8Byte ⟨i⟩ h else 0

@[inline] def fastSlice (s : String) (b e : Nat) : String :=
  if b ≥ e then "" else String.Pos.Raw.extract s ⟨b⟩ ⟨e⟩

/-- Trim ASCII whitespace within byte range `[b, e)` of `s` and extract once (zero `List Char`). -/
def fastTrimSlice (s : String) (b0 e0 : Nat) : String := Id.run do
  let n := s.utf8ByteSize
  let mut b := min b0 n
  let mut e := min e0 n
  while b < e && isAsciiWs (fastByteAt s b) do b := b + 1
  while e > b && isAsciiWs (fastByteAt s (e - 1)) do e := e - 1
  return fastSlice s b e

/-- Zero-allocation exact UTF-8 byte substring check (replaces `(s.splitOn sub).length > 1`). -/
def fastHasSub (s sub : String) : Bool := Id.run do
  let m := sub.utf8ByteSize
  if m == 0 then return true
  let n := s.utf8ByteSize
  if m > n then return false
  let b0 := fastByteAt sub 0
  let lim := n - m
  let mut i := 0
  while i ≤ lim do
    if fastByteAt s i == b0 then
      let mut j := 1
      while j < m && fastByteAt s (i + j) == fastByteAt sub j do
        j := j + 1
      if j == m then return true
    i := i + 1
  return false

/-- Fast ASCII single-byte count (zero `List Char` allocation). -/
def fastCountByte (s : String) (target : UInt8) : Nat := Id.run do
  let n := s.utf8ByteSize
  let mut c := 0
  let mut i := 0
  while i < n do
    if fastByteAt s i == target then c := c + 1
    i := i + 1
  return c

/-- Zero-`List Char` split at first ASCII whitespace run. -/
def fastSplitFirstWs (s : String) : String × String := Id.run do
  let n := s.utf8ByteSize
  let mut i := 0
  while i < n && !isAsciiWs (fastByteAt s i) do i := i + 1
  let head := fastSlice s 0 i
  let mut j := i
  while j < n && isAsciiWs (fastByteAt s j) do j := j + 1
  return (head, fastSlice s j n)

/-- Fast byte-index line splitter (replaces `(s.splitOn "\n").toArray` without intermediate `List`). -/
def fastSplitLines (s : String) : Array String := Id.run do
  let n := s.utf8ByteSize
  let mut out : Array String := Array.mkEmpty (n / 36 + 8)
  let mut start := 0
  let mut i := 0
  while i < n do
    if fastByteAt s i == 10 then
      out := out.push (fastSlice s start i)
      start := i + 1
    i := i + 1
  out := out.push (fastSlice s start n)
  return out

/-- First non-ASCII-whitespace byte in `s`, or `0` if blank (zero allocation). -/
def firstNonWsByte (s : String) : UInt8 := Id.run do
  let n := s.utf8ByteSize
  let mut i := 0
  while i < n do
    let b := fastByteAt s i
    if !isAsciiWs b then return b
    i := i + 1
  return 0

/-- Prefix of `s` strictly before the first `.` byte (zero `List String` allocation). -/
def fastBeforeDot (s : String) : String := Id.run do
  let n := s.utf8ByteSize
  let mut i := 0
  while i < n do
    if fastByteAt s i == 46 then return fastSlice s 0 i
    i := i + 1
  return s

/-- Fast ASCII whitespace-delimited identifier check (`[A-Za-z0-9_.$%]`). -/
@[inline] def isPtxIdentByte (b : UInt8) : Bool :=
  (48 ≤ b && b ≤ 57) || (65 ≤ b && b ≤ 90) || (97 ≤ b && b ≤ 122) ||
  b == 95 || b == 46 || b == 36 || b == 37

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
  let n := s.utf8ByteSize
  let mut out : Array String := #[]
  let mut i := 0
  while i < n do
    if fastByteAt s i == 34 then
      i := i + 1
      let start := i
      let mut hasEsc := false
      while i < n && fastByteAt s i != 34 do
        if fastByteAt s i == 92 && i + 1 < n then
          hasEsc := true
          i := i + 2
        else
          i := i + 1
      if !hasEsc then
        out := out.push (fastSlice s start i)
      else
        let mut buf : ByteArray := ByteArray.emptyWithCapacity (i - start)
        let mut j := start
        while j < i do
          if fastByteAt s j == 92 && j + 1 < i then
            buf := buf.push (fastByteAt s (j + 1))
            j := j + 2
          else
            buf := buf.push (fastByteAt s j)
            j := j + 1
        out := out.push (String.fromUTF8! buf)
      if i < n && fastByteAt s i == 34 then
        i := i + 1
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
  fastHasSub path "/triton/language/" ||
  fastHasSub path "/triton/experimental/gluon/language/" ||
  fastHasSub path "/triton/runtime/" ||
  fastHasSub path "/cuda/include/" ||
  fastHasSub path "/targets/x86_64-linux/include/" ||
  fastHasSub path "/targets/sbsa-linux/include/" ||
  fastHasSub path "/cutlass/include/" ||
  fastHasSub path "/include/hip/" ||
  fastHasSub path "/include/rocprim/" ||
  fastHasSub path "/include/cub/" ||
  fastHasSub path "/include/thrust/" ||
  fastHasSub path "/include/c++/" ||
  fastHasSub path "device_atomic_functions.hpp" ||
  fastHasSub path "sm_32_atomic_functions.hpp" ||
  path.startsWith "/usr/include/" ||
  path.startsWith "/usr/local/cuda/include/" ||
  path.startsWith "/opt/rocm/include/" ||
  path.startsWith "triton/language/" ||
  path.startsWith "triton/experimental/gluon/language/"

/-- True for vendor-library mangled kernel symbols (CUB, Thrust, libcu++, hipCUB, rocPRIM)
    that can be excluded with `--first-party-only`. -/
def isVendorMangledKernel (name : String) : Bool :=
  fastHasSub name "_ZN3cub" || fastHasSub name "_ZN6thrust" || fastHasSub name "_ZN4cuda" ||
  fastHasSub name "_ZN6hipcub" || fastHasSub name "_ZN7rocprim" || fastHasSub name "_ZN14at_cuda_detail3cub"

/-- Deterministic bounded-worker parallel map over an array using `Task.spawn`.
    Preserves exact input order and falls back to sequential `Array.map` for small arrays. -/
def parallelMapChunked {α β : Type} (xs : Array α) (f : α → β) (maxWorkers : Nat := 8) : Array β :=
  if xs.size < 2 || maxWorkers ≤ 1 then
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

/-- Deterministic load-balanced parallel map using greedy LPT (Longest Processing Time first)
    bin packing by `weight`, avoiding straggler chunks when a few kernels dominate runtime.
    Reassembles output in exact original index order. -/
def parallelMapBalanced {α β : Type} (xs : Array α) (weight : α → Nat)
    (f : α → β) (maxWorkers : Nat := 8) : Array β :=
  if xs.size < 2 || maxWorkers ≤ 1 then
    xs.map f
  else Id.run do
    let n := xs.size
    let nw := min maxWorkers n
    let order : Array (Nat × Nat × α) := xs.mapIdx fun i x => (weight x, i, x)
    let sorted := order.qsort (fun a b => a.1 > b.1)
    let mut buckets : Array (Array (Nat × α)) := Array.replicate nw #[]
    let mut loads : Array Nat := Array.replicate nw 0
    for (w, idx, item) in sorted do
      let mut best := 0
      let mut bestLoad := loads[0]!
      for b in [1:nw] do
        if loads[b]! < bestLoad then
          best := b
          bestLoad := loads[b]!
      buckets := buckets.set! best (buckets[best]!.push (idx, item))
      loads := loads.set! best (bestLoad + max 1 w)
    let mut tasks : Array (Task (Array (Nat × β))) := Array.mkEmpty nw
    for b in [0:nw] do
      let items := buckets[b]!
      if !items.isEmpty then
        tasks := tasks.push (Task.spawn (prio := .dedicated) fun _ =>
          items.map fun (idx, item) => (idx, f item))
    let mut slots : Array (Option β) := Array.replicate n none
    for t in tasks do
      for (idx, val) in t.get do
        slots := slots.set! idx (some val)
    let mut out : Array β := Array.mkEmpty n
    for opt in slots do
      if let some v := opt then out := out.push v
    return out

end TileCert.Isa
