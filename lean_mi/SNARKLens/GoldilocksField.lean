import SNARKLens.Constants
import SNARKLens.Polynomials

/-!
# Concrete Goldilocks Fields `F_p` (`GoldilocksF`) and `E = F_p[X] / (X^3 - 2)` (`GoldilocksE`)

Machine-checked proof (zero `sorry`, zero `native_decide`, zero custom axioms) that:
1. `GOLDILOCKS_P = 2^64 - 2^32 + 1` is prime (via Proth/Pocklington criterion with witness `a = 7`
   and Fermat's Little Theorem).
2. `GoldilocksF` (`F_p`) is a `FiniteField` with `fieldCard GoldilocksF = GOLDILOCKS_P`.
3. `NR = 2` is a cubic non-residue in `F_p` (`∀ r : GoldilocksF, r^3 ≠ 2`, via `2^((p-1)/3) % p = 2^32 - 1 ≠ 1`).
4. `GoldilocksE` (`c0 + c1 X + c2 X^2 ∈ F_p[X]/(X^3 - 2)`, matching `struct E` in
   `blocks/field/field.h:78-109` 1-to-1) is a `FiniteField` with
   `fieldCard GoldilocksE = GOLDILOCKS_P ^ 3`.

This guarantees 100% non-vacuity of `FiniteField` and instantiates Theorems 2 & 3 directly on
FlashProve's actual 192-bit cubic Goldilocks extension field `E`.
-/

namespace SNARKLens

/-! ### Elementary Primality, Bézout's Identity, & Fermat's Little Theorem -/

/-- Elementary primality predicate on `Nat`. -/
def IsPrimeNat (p : Nat) : Prop :=
  2 ≤ p ∧ ∀ d : Nat, d ∣ p → d = 1 ∨ d = p

/-- Constructive Bézout identity over `Int` via Euclidean algorithm on `Nat`. -/
theorem exists_bezout : ∀ a b : Nat, ∃ x y : Int,
    (Nat.gcd a b : Int) = (a : Int) * x + (b : Int) * y := by
  intro a b
  induction b using Nat.strongRecOn generalizing a with
  | ind b ih =>
    by_cases hb : b = 0
    · subst hb
      refine ⟨1, 0, ?_⟩
      simp
    · have hb_pos : 0 < b := Nat.pos_of_ne_zero hb
      have hmod_lt : a % b < b := Nat.mod_lt a hb_pos
      rcases ih (a % b) hmod_lt b with ⟨x', y', hxy⟩
      have hgcd : Nat.gcd a b = Nat.gcd b (a % b) := by
        rw [Nat.gcd_comm a b, Nat.gcd_rec, Nat.gcd_comm]
      have hdiv : b * (a / b) + a % b = a := Nat.div_add_mod a b
      have hdiv_int : (b : Int) * ((a / b : Nat) : Int) + ((a % b : Nat) : Int) = (a : Int) := by
        have := congrArg (fun n : Nat => (n : Int)) hdiv
        simpa [Int.natCast_add, Int.natCast_mul] using this
      refine ⟨y', x' - ((a / b : Nat) : Int) * y', ?_⟩
      rw [hgcd, hxy]
      have hrem : ((a % b : Nat) : Int) = (a : Int) - (b : Int) * ((a / b : Nat) : Int) := by omega
      rw [hrem, Int.sub_mul, Int.mul_sub, Int.mul_assoc]
      omega

/-- Bézout-based Euclid's lemma: if `p` is prime and `p ∣ a * b`, then `p ∣ a ∨ p ∣ b`. -/
theorem prime_dvd_mul {p a b : Nat} (hp : IsPrimeNat p) (h : p ∣ a * b) :
    p ∣ a ∨ p ∣ b := by
  by_cases ha : p ∣ a
  · exact Or.inl ha
  · right
    have hgcd_dvd : Nat.gcd p a ∣ p := Nat.gcd_dvd_left p a
    have hgcd1 : Nat.gcd p a = 1 := by
      rcases hp.2 _ hgcd_dvd with h1 | hpeq
      · exact h1
      · exfalso
        have : p ∣ a := hpeq ▸ Nat.gcd_dvd_right p a
        exact ha this
    rcases exists_bezout p a with ⟨x, y, hbez⟩
    rw [hgcd1] at hbez
    rcases h with ⟨k, hk⟩
    have hdvd_int : (p : Int) ∣ (b : Int) := by
      refine ⟨(b : Int) * x + (k : Int) * y, ?_⟩
      have hab : (a : Int) * (b : Int) = (p : Int) * (k : Int) := by
        have := congrArg (fun n : Nat => (n : Int)) hk
        simpa [Int.natCast_mul] using this
      have h1 : (1 : Int) * (b : Int) = (b : Int) := Int.one_mul _
      calc
        (b : Int) = ((1 : Nat) : Int) * (b : Int) := h1.symm
        _ = ((p : Int) * x + (a : Int) * y) * (b : Int) := by rw [← hbez]
        _ = (p : Int) * x * (b : Int) + (a : Int) * y * (b : Int) := Int.add_mul _ _ _
        _ = (p : Int) * ((b : Int) * x) + ((a : Int) * (b : Int)) * y := by
              congr 1
              · rw [Int.mul_assoc, Int.mul_comm x (b : Int)]
              · rw [Int.mul_assoc, Int.mul_comm y (b : Int), ← Int.mul_assoc]
        _ = (p : Int) * ((b : Int) * x) + ((p : Int) * (k : Int)) * y := by rw [hab]
        _ = (p : Int) * ((b : Int) * x + (k : Int) * y) := by
              rw [Int.mul_assoc (p : Int) (k : Int), ← Int.mul_add]
    exact Int.ofNat_dvd.mp hdvd_int

/-- Binomial coefficients for Fermat's Little Theorem. -/
private def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

private theorem binom_gt : ∀ a b, a < b → binom a b = 0
  | 0, 0, h => absurd h (by omega)
  | 0, _ + 1, _ => rfl
  | m + 1, 0, h => absurd h (by omega)
  | m + 1, k + 1, h => by
    simp only [binom, binom_gt m k (by omega), binom_gt m (k + 1) (by omega)]

private theorem binom_self : ∀ n, binom n n = 1
  | 0 => rfl
  | n + 1 => by
    simp only [binom, binom_self n, binom_gt n (n + 1) (Nat.lt_succ_self n), Nat.add_zero]

private theorem binom_zero (m : Nat) : binom m 0 = 1 := by
  cases m <;> rfl

private theorem binom_one : ∀ m, binom m 1 = m
  | 0 => rfl
  | j + 1 => by
    have : binom (j + 1) 1 = binom j 0 + binom j 1 := rfl
    rw [this, binom_zero j, binom_one j]
    omega

private theorem mul_binom_succ : ∀ n k, (n + 1) * binom n k = (k + 1) * binom (n + 1) (k + 1)
  | 0, 0 => rfl
  | 0, k + 1 => by simp [binom]
  | n + 1, 0 => by
    change (n + 2) * binom (n + 1) 0 = 1 * binom (n + 2) 1
    rw [binom_zero (n + 1), binom_one (n + 2)]
    omega
  | n + 1, k + 1 => by
    have h1 : (n + 1) * binom n k = (k + 1) * binom (n + 1) (k + 1) := mul_binom_succ n k
    have h2 : (n + 1) * binom n (k + 1) = (k + 2) * binom (n + 1) (k + 2) := mul_binom_succ n (k + 1)
    have hrec1 : binom (n + 1) (k + 1) = binom n k + binom n (k + 1) := rfl
    have hrec2 : binom (n + 2) (k + 2) = binom (n + 1) (k + 1) + binom (n + 1) (k + 2) := rfl
    change (n + 2) * binom (n + 1) (k + 1) = (k + 2) * binom (n + 2) (k + 2)
    have hL : (n + 2) * binom (n + 1) (k + 1) =
        (n + 1) * binom n k + (n + 1) * binom n (k + 1) + binom (n + 1) (k + 1) := by
      have hA : (n + 2) * binom (n + 1) (k + 1) =
          (n + 1) * binom (n + 1) (k + 1) + binom (n + 1) (k + 1) := by
        rw [Nat.add_mul (n + 1) 1, Nat.one_mul]
      rw [hA, hrec1, Nat.mul_add]
    have hR : (k + 2) * (binom (n + 1) (k + 1) + binom (n + 1) (k + 2)) =
        (k + 1) * binom (n + 1) (k + 1) + binom (n + 1) (k + 1) +
        (k + 2) * binom (n + 1) (k + 2) := by
      rw [Nat.mul_add, Nat.add_mul (k + 1) 1, Nat.one_mul]
    rw [hrec2, hL, hR, h1, h2]
    omega

private theorem prime_dvd_binom {p k : Nat} (hp : IsPrimeNat p) (hk0 : 0 < k) (hkp : k < p) :
    p ∣ binom p k := by
  have hp1 : p = (p - 1) + 1 := by have := hp.1; omega
  have hk1 : k = (k - 1) + 1 := by omega
  have hmul := mul_binom_succ (p - 1) (k - 1)
  rw [← hp1, ← hk1] at hmul
  have hdvd : p ∣ k * binom p k := ⟨binom (p - 1) (k - 1), hmul.symm⟩
  rcases prime_dvd_mul hp hdvd with hpk | hpb
  · exfalso
    have hle : p ≤ k := Nat.le_of_dvd hk0 hpk
    omega
  · exact hpb

/-- Sum of `f 0 + ... + f (n - 1)` over `Nat`. -/
private def sumNat (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumNat f n + f n

private theorem sumNat_succ (f : Nat → Nat) (n : Nat) :
    sumNat f (n + 1) = sumNat f n + f n := rfl

private theorem sumNat_shift (m : Nat) (f : Nat → Nat) :
    sumNat f (m + 1) = f 0 + sumNat (fun k => f (k + 1)) m := by
  induction m with
  | zero => simp [sumNat]
  | succ j ih =>
    rw [sumNat_succ f (j + 1), sumNat_succ (fun k => f (k + 1)) j, ih]
    omega

private theorem dvd_sumNat {p : Nat} {f : Nat → Nat} {n : Nat}
    (h : ∀ i, i < n → p ∣ f i) : p ∣ sumNat f n := by
  induction n with
  | zero => exact ⟨0, rfl⟩
  | succ k ih =>
    simp only [sumNat]
    exact Nat.dvd_add (ih (fun i hi => h i (Nat.lt_succ_of_lt hi))) (h k (Nat.lt_succ_self k))

private theorem sumNat_mul_left (c : Nat) (f : Nat → Nat) (n : Nat) :
    sumNat (fun i => c * f i) n = c * sumNat f n := by
  induction n with
  | zero => simp [sumNat]
  | succ k ih => simp only [sumNat, ih, Nat.mul_add]

private theorem sumNat_add (f g : Nat → Nat) (n : Nat) :
    sumNat (fun i => f i + g i) n = sumNat f n + sumNat g n := by
  induction n with
  | zero => simp [sumNat]
  | succ k ih => simp only [sumNat, ih]; omega

/-- Binomial theorem `(a + 1)^n = ∑_{k=0}^{n} binom n k * a^k`. -/
private theorem add_one_pow_eq (a : Nat) :
    ∀ n, (a + 1) ^ n = sumNat (fun k => binom n k * a ^ k) (n + 1)
  | 0 => by simp [sumNat, binom]
  | n + 1 => by
    rw [Nat.pow_succ, add_one_pow_eq a n, Nat.mul_add, Nat.mul_one, Nat.mul_comm _ a,
        ← sumNat_mul_left]
    rw [sumNat_shift (n + 1) (fun k => binom (n + 1) k * a ^ k)]
    have h0 : binom (n + 1) 0 * a ^ 0 = 1 := by simp [binom]
    rw [h0]
    have hsplit : sumNat (fun k => binom (n + 1) (k + 1) * a ^ (k + 1)) (n + 1) =
        sumNat (fun k => binom n k * a ^ (k + 1)) (n + 1) +
        sumNat (fun k => binom n (k + 1) * a ^ (k + 1)) (n + 1) := by
      rw [← sumNat_add]
      congr 1
      funext k
      simp only [binom, Nat.add_mul]
    rw [hsplit]
    have hterm1 : sumNat (fun k => a * (binom n k * a ^ k)) (n + 1) =
        sumNat (fun k => binom n k * a ^ (k + 1)) (n + 1) := by
      congr 1
      funext k
      rw [Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_comm a (binom n k), Nat.mul_assoc,
          Nat.mul_comm a (a ^ k)]
    have hterm2 : sumNat (fun k => binom n k * a ^ k) (n + 1) =
        1 + sumNat (fun k => binom n (k + 1) * a ^ (k + 1)) (n + 1) := by
      rw [sumNat_shift n (fun k => binom n k * a ^ k)]
      have h0' : binom n 0 * a ^ 0 = 1 := by simp [binom]
      rw [h0', sumNat_succ (fun k => binom n (k + 1) * a ^ (k + 1)) n,
          binom_gt n (n + 1) (Nat.lt_succ_self n), Nat.zero_mul, Nat.add_zero]
    rw [hterm1, hterm2]
    omega

/-- Freshman's dream mod prime `p`: `(a + 1)^p % p = (a^p + 1) % p`. -/
private theorem add_one_pow_mod_prime {p : Nat} (hp : IsPrimeNat p) (a : Nat) :
    (a + 1) ^ p % p = (a ^ p + 1) % p := by
  have hp1 : 1 ≤ p := Nat.le_trans (by decide) hp.1
  rw [add_one_pow_eq a p, sumNat_succ, binom_self, Nat.one_mul]
  have hshift : sumNat (fun k => binom p k * a ^ k) p =
      1 + sumNat (fun k => binom p (k + 1) * a ^ (k + 1)) (p - 1) := by
    have hp' : p = (p - 1) + 1 := by omega
    calc
      sumNat (fun k => binom p k * a ^ k) p
          = sumNat (fun k => binom p k * a ^ k) ((p - 1) + 1) := by rw [← hp']
      _   = binom p 0 * a ^ 0 + sumNat (fun k => binom p (k + 1) * a ^ (k + 1)) (p - 1) :=
              sumNat_shift (p - 1) _
      _   = 1 + sumNat (fun k => binom p (k + 1) * a ^ (k + 1)) (p - 1) := by simp [binom]
  rw [hshift]
  have hdvd_mid : p ∣ sumNat (fun k => binom p (k + 1) * a ^ (k + 1)) (p - 1) := by
    apply dvd_sumNat
    intro k hk
    have hdiv := prime_dvd_binom hp (Nat.succ_pos k) (by omega)
    exact Nat.dvd_mul_right_of_dvd hdiv _
  rcases hdvd_mid with ⟨m, hm⟩
  rw [hm]
  have hrearr : 1 + p * m + a ^ p = (a ^ p + 1) + p * m := by omega
  rw [hrearr, Nat.add_mul_mod_self_left]

/-- Fermat's Little Theorem (additive form): for any prime `p` and `a : Nat`, `a^p % p = a % p`. -/
theorem fermat_pow_mod {p : Nat} (hp : IsPrimeNat p) (a : Nat) :
    a ^ p % p = a % p := by
  induction a with
  | zero =>
    have hp0 : p ≠ 0 := by have := hp.1; omega
    rw [Nat.zero_pow (Nat.pos_of_ne_zero hp0)]
  | succ k ih =>
    rw [add_one_pow_mod_prime hp k, Nat.add_mod, ih, ← Nat.add_mod]

/-- Fermat's Little Theorem: for any prime `p` and `a` with `¬ (p ∣ a)`, `a^(p - 1) % p = 1`. -/
theorem fermat_little {p : Nat} (hp : IsPrimeNat p) {a : Nat} (ha : ¬ (p ∣ a)) :
    a ^ (p - 1) % p = 1 := by
  have hp1 : 1 ≤ p := Nat.le_trans (by decide) hp.1
  have hpow : a ^ p = a * a ^ (p - 1) := by
    have : p = (p - 1) + 1 := by omega
    calc
      a ^ p = a ^ ((p - 1) + 1) := by rw [← this]
      _     = a ^ (p - 1) * a := Nat.pow_succ a (p - 1)
      _     = a * a ^ (p - 1) := Nat.mul_comm _ _
  have h0 : a ^ (p - 1) ≥ 1 := by
    have ha_pos : 0 < a := by
      by_cases h : a = 0
      · exfalso; rw [h] at ha; exact ha (Nat.dvd_zero p)
      · omega
    exact Nat.pow_pos ha_pos
  have hmod : (a * a ^ (p - 1)) % p = a % p := by
    rw [← hpow]
    exact fermat_pow_mod hp a
  have hdvd : p ∣ a * (a ^ (p - 1) - 1) := by
    have hmul : a * (a ^ (p - 1) - 1) + a = a * a ^ (p - 1) := by
      have : a ^ (p - 1) = (a ^ (p - 1) - 1) + 1 := by omega
      calc
        a * (a ^ (p - 1) - 1) + a = a * ((a ^ (p - 1) - 1) + 1) := by rw [Nat.mul_add, Nat.mul_one]
        _ = a * a ^ (p - 1) := by rw [← this]
    have h1 : (a * (a ^ (p - 1) - 1) + a) % p = a % p := by rw [hmul]; exact hmod
    have h2 : a * (a ^ (p - 1) - 1) % p = 0 := by
      have hp_pos : 0 < p := by have := hp.1; omega
      have hsub := Nat.add_mod (a * (a ^ (p - 1) - 1)) a p
      rw [h1] at hsub
      have hlt1 : a * (a ^ (p - 1) - 1) % p < p := Nat.mod_lt _ hp_pos
      have hlt2 : a % p < p := Nat.mod_lt _ hp_pos
      let r1 := a * (a ^ (p - 1) - 1) % p
      let r2 := a % p
      change r2 = (r1 + r2) % p at hsub
      change r1 = 0
      by_cases hsum : r1 + r2 < p
      · rw [Nat.mod_eq_of_lt hsum] at hsub; omega
      · have hge : p ≤ r1 + r2 := by omega
        have hlt_sub : r1 + r2 - p < p := by omega
        rw [Nat.mod_eq_sub_mod hge, Nat.mod_eq_of_lt hlt_sub] at hsub
        omega
    exact Nat.dvd_of_mod_eq_zero h2
  rcases prime_dvd_mul hp hdvd with hpa | hpm
  · exact absurd hpa ha
  · rcases hpm with ⟨k, hk⟩
    have heq : a ^ (p - 1) = 1 + p * k := by omega
    rw [heq, Nat.add_mul_mod_self_left]
    exact Nat.mod_eq_of_lt (by have := hp.1; omega)

/-! ### Fast Kernel-Checked Modular Exponentiation & Primality of `GOLDILOCKS_P` -/

/-- One binary-exponentiation step: `(base, exp, acc) ↦ (base^2 mod m, exp/2, acc * base^(exp%2) mod m)`. -/
def powModStep (m : Nat) (s : Nat × Nat × Nat) : Nat × Nat × Nat :=
  let (base, exp, acc) := s
  let acc' := if exp % 2 == 1 then (acc * base) % m else acc
  ((base * base) % m, exp / 2, acc')

/-- 8 binary-exponentiation steps (unrolled so 64 bits uses recursion depth only 8). -/
def powModStep8 (m : Nat) (s : Nat × Nat × Nat) : Nat × Nat × Nat :=
  powModStep m (powModStep m (powModStep m (powModStep m
    (powModStep m (powModStep m (powModStep m (powModStep m s)))))))

/-- 64-bit modular exponentiation `(base ^ exp) % m` (exact for all `exp < 2^64`). -/
def powMod64 (base exp m : Nat) : Nat :=
  let s := (base % m, exp, 1 % m)
  let s := powModStep8 m (powModStep8 m (powModStep8 m (powModStep8 m
             (powModStep8 m (powModStep8 m (powModStep8 m (powModStep8 m s)))))))
  s.2.2

private theorem pow_mod_eq_mod_pow (a k m : Nat) : (a % m) ^ k % m = a ^ k % m := by
  induction k with
  | zero => simp
  | succ j ih =>
    rw [Nat.pow_succ, Nat.pow_succ, Nat.mul_mod, ih, Nat.mod_mod, ← Nat.mul_mod]

private theorem powModStep_inv (m base exp acc : Nat) :
    let s' := powModStep m (base, exp, acc)
    (s'.2.2 * s'.1 ^ s'.2.1) % m = (acc * base ^ exp) % m := by
  simp only [powModStep]
  have hsq : (base * base) ^ (exp / 2) = base ^ (2 * (exp / 2)) := by
    rw [← Nat.pow_two, ← Nat.pow_mul]
  by_cases hodd : exp % 2 = 1
  · have hb : (exp % 2 == 1) = true := by simp [hodd]
    simp only [hb, ↓reduceIte]
    have hexp_eq : exp = 2 * (exp / 2) + 1 := by omega
    rw [Nat.mul_mod, Nat.mod_mod, pow_mod_eq_mod_pow, hsq, ← Nat.mul_mod, Nat.mul_assoc,
        Nat.mul_comm base (base ^ (2 * (exp / 2))), ← Nat.pow_succ, Nat.succ_eq_add_one, ← hexp_eq]
  · have heven : exp % 2 = 0 := by omega
    have hb : (exp % 2 == 1) = false := by simp [heven]
    simp only [hb, Bool.false_eq_true, ↓reduceIte]
    have hexp_eq : exp = 2 * (exp / 2) := by omega
    rw [Nat.mul_mod, pow_mod_eq_mod_pow, hsq, ← Nat.mul_mod, ← hexp_eq]

private theorem powModStep_inv' (m : Nat) (s : Nat × Nat × Nat) :
    ((powModStep m s).2.2 * (powModStep m s).1 ^ (powModStep m s).2.1) % m =
    (s.2.2 * s.1 ^ s.2.1) % m := by
  rcases s with ⟨b, e, a⟩
  exact powModStep_inv m b e a

private theorem powModStep_exp (m : Nat) (s : Nat × Nat × Nat) :
    (powModStep m s).2.1 = s.2.1 / 2 := rfl

private theorem powModStep8_inv (m : Nat) (s : Nat × Nat × Nat) :
    ((powModStep8 m s).2.2 * (powModStep8 m s).1 ^ (powModStep8 m s).2.1) % m =
    (s.2.2 * s.1 ^ s.2.1) % m := by
  unfold powModStep8
  repeat rw [powModStep_inv']

private theorem powModStep8_exp (m : Nat) (s : Nat × Nat × Nat) :
    (powModStep8 m s).2.1 = s.2.1 / 2 ^ 8 := by
  unfold powModStep8
  simp only [powModStep_exp, Nat.div_div_eq_div_mul]

theorem powMod64_eq (base exp m : Nat) (hexp : exp < 2 ^ 64) :
    powMod64 base exp m = base ^ exp % m := by
  unfold powMod64
  let s0 : Nat × Nat × Nat := (base % m, exp, 1 % m)
  let s1 := powModStep8 m s0
  let s2 := powModStep8 m s1
  let s3 := powModStep8 m s2
  let s4 := powModStep8 m s3
  let s5 := powModStep8 m s4
  let s6 := powModStep8 m s5
  let s7 := powModStep8 m s6
  let s8 := powModStep8 m s7
  change s8.2.2 = base ^ exp % m
  have hinv : (s8.2.2 * s8.1 ^ s8.2.1) % m = (s0.2.2 * s0.1 ^ s0.2.1) % m := by
    dsimp only [s8, s7, s6, s5, s4, s3, s2, s1]
    rw [powModStep8_inv, powModStep8_inv, powModStep8_inv, powModStep8_inv,
        powModStep8_inv, powModStep8_inv, powModStep8_inv, powModStep8_inv]
  have hexp8 : s8.2.1 = 0 := by
    dsimp only [s8, s7, s6, s5, s4, s3, s2, s1, s0]
    simp only [powModStep8_exp, Nat.div_div_eq_div_mul]
    exact Nat.div_eq_of_lt hexp
  have hacc_lt : s8.2.2 < m ∨ m = 0 := by
    -- Actually simpler: `powMod64` returns `s8.2.2`, and if `m > 0` we check `s8.2.2 < m`.
    -- Wait: if `exp = 0` we still have `1 % m < m` when `m > 0`, and every step preserves `< m`!
    have hstep_lt : ∀ s : Nat × Nat × Nat, (s.2.2 < m ∨ m = 0) →
        ((powModStep m s).2.2 < m ∨ m = 0) := by
      intro ⟨b, e, a⟩ ha
      by_cases hm0 : m = 0
      · exact Or.inr hm0
      · left
        have hm_pos : 0 < m := Nat.pos_of_ne_zero hm0
        simp only [powModStep]
        by_cases hodd : (e % 2 == 1) = true
        · rw [if_pos hodd]; exact Nat.mod_lt _ hm_pos
        · rw [if_neg hodd]; exact ha.resolve_right hm0
    have h8_lt : ∀ s : Nat × Nat × Nat, (s.2.2 < m ∨ m = 0) →
        ((powModStep8 m s).2.2 < m ∨ m = 0) := by
      intro s hs
      unfold powModStep8
      exact hstep_lt _ (hstep_lt _ (hstep_lt _ (hstep_lt _
        (hstep_lt _ (hstep_lt _ (hstep_lt _ (hstep_lt _ hs)))))))
    have h0_lt : s0.2.2 < m ∨ m = 0 := by
      by_cases hm0 : m = 0
      · exact Or.inr hm0
      · exact Or.inl (Nat.mod_lt 1 (Nat.pos_of_ne_zero hm0))
    exact h8_lt _ (h8_lt _ (h8_lt _ (h8_lt _ (h8_lt _ (h8_lt _ (h8_lt _ (h8_lt _ h0_lt)))))))
  rw [hexp8, Nat.pow_zero, Nat.mul_one] at hinv
  have hs0_rhs : (s0.2.2 * s0.1 ^ s0.2.1) % m = base ^ exp % m := by
    simp only [s0]
    rw [Nat.mul_mod, Nat.mod_mod, pow_mod_eq_mod_pow, ← Nat.mul_mod, Nat.one_mul]
  rw [hs0_rhs] at hinv
  rcases hacc_lt with hlt | hm0
  · rwa [Nat.mod_eq_of_lt hlt] at hinv
  · subst hm0; simpa using hinv

/-- Kernel-checked Proth witness: `7^((p-1)/2) ≡ p - 1 (mod p)` (depth 8, pure `rfl`!). -/
private theorem goldilocks_proth_witness_aux :
    powMod64 7 ((GOLDILOCKS_P - 1) / 2) GOLDILOCKS_P = GOLDILOCKS_P - 1 := rfl

theorem goldilocks_proth_witness :
    7 ^ ((GOLDILOCKS_P - 1) / 2) % GOLDILOCKS_P = GOLDILOCKS_P - 1 := by
  have h := goldilocks_proth_witness_aux
  rwa [powMod64_eq 7 ((GOLDILOCKS_P - 1) / 2) GOLDILOCKS_P (by decide)] at h

/-- Kernel-checked cubic non-residue witness: `2^((p-1)/3) % p = 4294967295 ≠ 1` (pure `rfl`!). -/
private theorem goldilocks_nr_witness_aux :
    powMod64 2 ((GOLDILOCKS_P - 1) / 3) GOLDILOCKS_P = 4294967295 := rfl

theorem goldilocks_nr_witness :
    2 ^ ((GOLDILOCKS_P - 1) / 3) % GOLDILOCKS_P ≠ 1 := by
  have h := goldilocks_nr_witness_aux
  rw [powMod64_eq 2 ((GOLDILOCKS_P - 1) / 3) GOLDILOCKS_P (by decide)] at h
  rw [h]
  decide

/-- Helper: every `n ≥ 2` has a prime divisor `q ∣ n`. -/
private theorem exists_prime_dvd : ∀ n : Nat, 2 ≤ n → ∃ q, IsPrimeNat q ∧ q ∣ n := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro hn
    by_cases hp : IsPrimeNat n
    · exact ⟨n, hp, Nat.dvd_refl n⟩
    · unfold IsPrimeNat at hp
      have hnotall : ¬ ∀ d, d ∣ n → d = 1 ∨ d = n := fun h => hp ⟨hn, h⟩
      have hex : ∃ d, 2 ≤ d ∧ d < n ∧ d ∣ n := by
        by_cases h : ∃ d, 2 ≤ d ∧ d < n ∧ d ∣ n
        · exact h
        · exfalso
          apply hnotall
          intro d hd
          have hd_pos : 0 < d := Nat.pos_of_dvd_of_pos hd (by omega)
          have hd_le : d ≤ n := Nat.le_of_dvd (by omega) hd
          by_cases h1 : d = 1
          · exact Or.inl h1
          · by_cases hn' : d = n
            · exact Or.inr hn'
            · exact absurd ⟨d, by omega, by omega, hd⟩ h
      rcases hex with ⟨d, hd2, hdlt, hdn⟩
      rcases ih d hdlt hd2 with ⟨q, hqp, hqd⟩
      exact ⟨q, hqp, Nat.dvd_trans hqd hdn⟩

/-- Helper: smallest positive `k` satisfying `P k` given an upper witness `N > 0`. -/
private theorem exists_least_pos (P : Nat → Prop) [DecidablePred P] :
    ∀ N, 0 < N → P N → ∃ m, 0 < m ∧ P m ∧ ∀ k, 0 < k → k < m → ¬ P k := by
  intro N
  induction N using Nat.strongRecOn with
  | ind N ih =>
    intro hN hPN
    by_cases hsm : ∃ k, 0 < k ∧ k < N ∧ P k
    · rcases hsm with ⟨k, hk0, hkN, hPk⟩
      exact ih k hkN hk0 hPk
    · refine ⟨N, hN, hPN, ?_⟩
      intro k hk0 hkN hPk
      exact hsm ⟨k, hk0, hkN, hPk⟩

/-- Helper: if `m ∣ 2^k * u` (`u` odd) and `¬ (m ∣ 2^(k-1) * u)`, then `2^k ∣ m`. -/
private theorem pow_two_dvd_of_not_prev :
    ∀ (k m u : Nat), u % 2 = 1 → 0 < k →
      m ∣ 2 ^ k * u → ¬ (m ∣ 2 ^ (k - 1) * u) → 2 ^ k ∣ m
  | 0, _, _, _, hk0, _, _ => absurd hk0 (by decide)
  | 1, m, u, _, _, hdvd, hndvd => by
    by_cases hev : 2 ∣ m
    · simpa using hev
    · exfalso
      have hodd : m % 2 = 1 := by omega
      have hm_dvd_u : m ∣ u := by
        rcases hdvd with ⟨c, hc⟩
        have h2u : 2 ^ 1 * u = 2 * u := by simp
        rw [h2u] at hc
        have hc_even : 2 ∣ c := by
          have hmod : (m * c) % 2 = 0 := by rw [← hc]; omega
          rw [Nat.mul_mod, hodd, Nat.one_mul, Nat.mod_mod] at hmod
          exact Nat.dvd_of_mod_eq_zero hmod
        rcases hc_even with ⟨c', hc'⟩
        refine ⟨c', ?_⟩
        rw [hc'] at hc
        have : m * (2 * c') = 2 * (m * c') := by rw [← Nat.mul_assoc, Nat.mul_comm m 2, Nat.mul_assoc]
        omega
      apply hndvd
      simpa using hm_dvd_u
  | k + 2, m, u, hu, _, hdvd, hndvd => by
    have hev : 2 ∣ m := by
      by_cases h2 : 2 ∣ m
      · exact h2
      · exfalso
        have hodd : m % 2 = 1 := by omega
        rcases hdvd with ⟨c, hc⟩
        have hpow : 2 ^ (k + 2) * u = 2 * (2 ^ (k + 1) * u) := by
          rw [Nat.pow_succ, Nat.mul_comm _ 2, Nat.mul_assoc]
        rw [hpow] at hc
        have hc_even : 2 ∣ c := by
          have hmod : (m * c) % 2 = 0 := by rw [← hc]; omega
          rw [Nat.mul_mod, hodd, Nat.one_mul, Nat.mod_mod] at hmod
          exact Nat.dvd_of_mod_eq_zero hmod
        rcases hc_even with ⟨c', hc'⟩
        apply hndvd
        have hsub : k + 2 - 1 = k + 1 := rfl
        rw [hsub]
        refine ⟨c', ?_⟩
        rw [hc'] at hc
        have : m * (2 * c') = 2 * (m * c') := by rw [← Nat.mul_assoc, Nat.mul_comm m 2, Nat.mul_assoc]
        omega
    rcases hev with ⟨m', hm'⟩
    have hdvd' : m' ∣ 2 ^ (k + 1) * u := by
      rcases hdvd with ⟨c, hc⟩
      refine ⟨c, ?_⟩
      have hpow : 2 ^ (k + 2) * u = 2 * (2 ^ (k + 1) * u) := by
        rw [Nat.pow_succ, Nat.mul_comm _ 2, Nat.mul_assoc]
      rw [hpow, hm', Nat.mul_assoc] at hc
      omega
    have hndvd' : ¬ (m' ∣ 2 ^ k * u) := by
      intro hdiv
      apply hndvd
      rcases hdiv with ⟨c, hc⟩
      refine ⟨c, ?_⟩
      have hsub : k + 2 - 1 = k + 1 := rfl
      rw [hsub, hm', Nat.pow_succ, Nat.mul_comm _ 2, Nat.mul_assoc, hc, Nat.mul_assoc]
    have hih := pow_two_dvd_of_not_prev (k + 1) m' u hu (Nat.succ_pos k) hdvd' hndvd'
    rcases hih with ⟨c, hc⟩
    refine ⟨c, ?_⟩
    have hpow2 : 2 ^ (k + 2) = 2 * 2 ^ (k + 1) := by
      rw [Nat.pow_succ, Nat.mul_comm]
    rw [hm', hc, hpow2, Nat.mul_assoc]

/-- **Machine-Checked Primality of Goldilocks Prime `p = 2^64 - 2^32 + 1`**:
    Proved via Proth/Pocklington criterion with witness `7^((p-1)/2) ≡ -1 (mod p)`
    and Fermat's Little Theorem (zero `sorry`, zero `native_decide`). -/
theorem goldilocks_p_prime : IsPrimeNat GOLDILOCKS_P := by
  have hfactor : ∀ q, IsPrimeNat q → q ∣ GOLDILOCKS_P → 2 ^ 32 + 1 ≤ q := by
    intro q hqp hq_dvd
    have hq_odd : q ≠ 2 := by
      intro h2
      subst h2
      have h0 : GOLDILOCKS_P % 2 = 0 := Nat.mod_eq_zero_of_dvd hq_dvd
      have h1 : GOLDILOCKS_P % 2 = 1 := by decide
      omega
    have hq3 : 3 ≤ q := by have := hqp.1; omega
    have hw := goldilocks_proth_witness
    have hdvd_p1 : GOLDILOCKS_P ∣ (7 ^ ((GOLDILOCKS_P - 1) / 2) + 1) := by
      apply Nat.dvd_of_mod_eq_zero
      rw [Nat.add_mod, hw]
      have : (GOLDILOCKS_P - 1 + 1 % GOLDILOCKS_P) % GOLDILOCKS_P = 0 := by decide
      exact this
    have hdvd_q1 : q ∣ (7 ^ ((GOLDILOCKS_P - 1) / 2) + 1) := Nat.dvd_trans hq_dvd hdvd_p1
    have hnot_q7 : ¬ (q ∣ 7) := by
      intro hq7
      have hpow_dvd : q ∣ 7 ^ ((GOLDILOCKS_P - 1) / 2) := by
        have hpos : (GOLDILOCKS_P - 1) / 2 = ((GOLDILOCKS_P - 1) / 2 - 1) + 1 := by decide
        rw [hpos, Nat.pow_succ]
        exact Nat.dvd_mul_left_of_dvd hq7 _
      have hq1 : q ∣ 1 := (Nat.dvd_add_right hpow_dvd).mp hdvd_q1
      have : q ≤ 1 := Nat.le_of_dvd (by decide) hq1
      omega
    have hhalf_ne1 : 7 ^ ((GOLDILOCKS_P - 1) / 2) % q ≠ 1 := by
      intro heq1
      have hmod0 : (7 ^ ((GOLDILOCKS_P - 1) / 2) + 1) % q = 0 := Nat.mod_eq_zero_of_dvd hdvd_q1
      rw [Nat.add_mod, heq1] at hmod0
      have h2lt : (1 + 1 % q) % q = 2 := by
        rw [Nat.mod_eq_of_lt (by omega : 1 < q)]
        exact Nat.mod_eq_of_lt (by omega : 2 < q)
      omega
    have hfull_eq1 : 7 ^ (GOLDILOCKS_P - 1) % q = 1 := by
      have h2 : GOLDILOCKS_P - 1 = ((GOLDILOCKS_P - 1) / 2) + ((GOLDILOCKS_P - 1) / 2) := by decide
      rw [h2, Nat.pow_add]
      have hmod_neg : (7 ^ ((GOLDILOCKS_P - 1) / 2) + 1) % q = 0 := Nat.mod_eq_zero_of_dvd hdvd_q1
      have h7mod : 7 ^ ((GOLDILOCKS_P - 1) / 2) % q = q - 1 := by
        have hlt := Nat.mod_lt (7 ^ ((GOLDILOCKS_P - 1) / 2)) (by omega : 0 < q)
        rw [Nat.add_mod, Nat.mod_eq_of_lt (by omega : 1 < q)] at hmod_neg
        have hsum_lt : 7 ^ ((GOLDILOCKS_P - 1) / 2) % q + 1 ≤ q := by omega
        by_cases hltq : 7 ^ ((GOLDILOCKS_P - 1) / 2) % q + 1 < q
        · rw [Nat.mod_eq_of_lt hltq] at hmod_neg; omega
        · omega
      rw [Nat.mul_mod, h7mod]
      have hsq : (q - 1) * (q - 1) = 1 + q * (q - 2) := by
        have hq1 : q - 1 = (q - 2) + 1 := by omega
        have hq2 : q = (q - 2) + 2 := by omega
        calc
          (q - 1) * (q - 1) = ((q - 2) + 1) * ((q - 2) + 1) := by rw [hq1]
          _ = (q - 2) * (q - 2) + 2 * (q - 2) + 1 := by
                rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.one_mul, Nat.mul_one]; omega
          _ = 1 + ((q - 2) + 2) * (q - 2) := by rw [Nat.add_mul]; omega
          _ = 1 + q * (q - 2) := by rw [← hq2]
      rw [hsq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
    have hferm : 7 ^ (q - 1) % q = 1 := fermat_little hqp hnot_q7
    rcases exists_least_pos (fun k => 7 ^ k % q = 1) (q - 1) (by omega) hferm with
      ⟨m, hm_pos, hm_eq1, hm_min⟩
    have hord_dvd : ∀ n, 7 ^ n % q = 1 → m ∣ n := by
      intro n hn
      have hrem_eq1 : 7 ^ (n % m) % q = 1 := by
        have hdiv := Nat.div_add_mod n m
        have hpow_m : ∀ t, 7 ^ (m * t) % q = 1 := by
          intro t
          induction t with
          | zero => simp [Nat.mod_eq_of_lt (by omega : 1 < q)]
          | succ j ih =>
            rw [Nat.mul_succ, Nat.pow_add, Nat.mul_mod, ih, hm_eq1, Nat.one_mul,
                Nat.mod_eq_of_lt (by omega : 1 < q)]
        rw [← hdiv, Nat.pow_add, Nat.mul_mod, hpow_m (n / m), Nat.one_mul, Nat.mod_mod] at hn
        exact hn
      by_cases hr0 : n % m = 0
      · exact Nat.dvd_of_mod_eq_zero hr0
      · exfalso
        exact hm_min (n % m) (Nat.pos_of_ne_zero hr0) (Nat.mod_lt n hm_pos) hrem_eq1
    have hm_dvd_p1 : m ∣ GOLDILOCKS_P - 1 := hord_dvd (GOLDILOCKS_P - 1) hfull_eq1
    have hm_ndvd_half : ¬ (m ∣ (GOLDILOCKS_P - 1) / 2) := by
      intro hd
      rcases hd with ⟨c, hc⟩
      have hpow_eq1 : 7 ^ ((GOLDILOCKS_P - 1) / 2) % q = 1 := by
        rw [hc]
        clear hc
        induction c with
        | zero => simp [Nat.mod_eq_of_lt (by omega : 1 < q)]
        | succ j ih =>
          rw [Nat.mul_succ, Nat.pow_add, Nat.mul_mod, ih, hm_eq1, Nat.one_mul,
              Nat.mod_eq_of_lt (by omega : 1 < q)]
      exact hhalf_ne1 hpow_eq1
    have hm_dvd_q1 : m ∣ q - 1 := hord_dvd (q - 1) hferm
    have hp1_fac : GOLDILOCKS_P - 1 = 2 ^ 32 * (2 ^ 32 - 1) := by decide
    have hhalf_fac : (GOLDILOCKS_P - 1) / 2 = 2 ^ 31 * (2 ^ 32 - 1) := by decide
    rw [hp1_fac] at hm_dvd_p1
    rw [hhalf_fac] at hm_ndvd_half
    have h232_dvd_m : 2 ^ 32 ∣ m :=
      pow_two_dvd_of_not_prev 32 m (2 ^ 32 - 1) (by decide) (by decide) hm_dvd_p1 hm_ndvd_half
    have h232_dvd_q1 : 2 ^ 32 ∣ q - 1 := Nat.dvd_trans h232_dvd_m hm_dvd_q1
    have hle : 2 ^ 32 ≤ q - 1 := Nat.le_of_dvd (by omega) h232_dvd_q1
    omega
  constructor
  · decide
  · intro d hd
    have hd_pos : 0 < d := Nat.pos_of_dvd_of_pos hd goldilocks_p_pos
    have hd_le : d ≤ GOLDILOCKS_P := Nat.le_of_dvd goldilocks_p_pos hd
    by_cases h1 : d = 1
    · exact Or.inl h1
    · by_cases hp : d = GOLDILOCKS_P
      · exact Or.inr hp
      · exfalso
        rcases hd with ⟨e, he⟩
        have he2 : 2 ≤ e := by
          by_cases he0 : e = 0
          · rw [he0, Nat.mul_zero] at he; have := goldilocks_p_pos; omega
          · by_cases he1 : e = 1
            · rw [he1, Nat.mul_one] at he; exact absurd he.symm hp
            · omega
        rcases exists_prime_dvd d (by omega) with ⟨q1, hq1p, hq1d⟩
        rcases exists_prime_dvd e he2 with ⟨q2, hq2p, hq2e⟩
        have hq1_le : 2 ^ 32 + 1 ≤ q1 := hfactor q1 hq1p (Nat.dvd_trans hq1d ⟨e, he⟩)
        have hq2_le : 2 ^ 32 + 1 ≤ q2 := hfactor q2 hq2p (Nat.dvd_trans hq2e ⟨d, by rw [Nat.mul_comm]; exact he⟩)
        have hq1_le_d : q1 ≤ d := Nat.le_of_dvd hd_pos hq1d
        have hq2_le_e : q2 ≤ e := Nat.le_of_dvd (by omega) hq2e
        have hprod_le : (2 ^ 32 + 1) * (2 ^ 32 + 1) ≤ GOLDILOCKS_P := by
          have h1 := Nat.mul_le_mul hq1_le hq2_le
          have h2 := Nat.mul_le_mul hq1_le_d hq2_le_e
          omega
        have hgt : GOLDILOCKS_P < (2 ^ 32 + 1) * (2 ^ 32 + 1) := by decide
        omega

/-! ### `GoldilocksF` (`F_p`) & `FiniteField GoldilocksF` Instance (`|F_p| = p`) -/

/-- Goldilocks prime field `F_p = Z / pZ` (distinct wrapper to avoid `Fin` operator diamonds). -/
structure GoldilocksF where
  val : Nat
  isLt : val < GOLDILOCKS_P
  deriving DecidableEq

namespace GoldilocksF

theorem ext {a b : GoldilocksF} (h : a.val = b.val) : a = b := by
  cases a; cases b; simp only at h; subst h; rfl

def ofFp (x : Fp) : GoldilocksF := ⟨x.val, x.isLt⟩
def toFp (x : GoldilocksF) : Fp := ⟨x.val, x.isLt⟩
def ofInt (x : Int) : GoldilocksF := ofFp (Fp.ofInt x)

def zero : GoldilocksF := ⟨0, goldilocks_p_pos⟩
def one : GoldilocksF := ⟨1, goldilocks_p_gt_one⟩
def two : GoldilocksF := ⟨2, by decide⟩
def add (a b : GoldilocksF) : GoldilocksF := ⟨(a.val + b.val) % GOLDILOCKS_P, Nat.mod_lt _ goldilocks_p_pos⟩
def neg (a : GoldilocksF) : GoldilocksF := ⟨(GOLDILOCKS_P - a.val) % GOLDILOCKS_P, Nat.mod_lt _ goldilocks_p_pos⟩
def sub (a b : GoldilocksF) : GoldilocksF := add a (neg b)
def mul (a b : GoldilocksF) : GoldilocksF := ⟨(a.val * b.val) % GOLDILOCKS_P, Nat.mod_lt _ goldilocks_p_pos⟩
def inv (a : GoldilocksF) : GoldilocksF :=
  ⟨powMod64 a.val (GOLDILOCKS_P - 2) GOLDILOCKS_P, by
    rw [powMod64_eq a.val (GOLDILOCKS_P - 2) GOLDILOCKS_P (by decide)]
    exact Nat.mod_lt _ goldilocks_p_pos⟩

instance : Field GoldilocksF where
  zero := zero
  one := one
  add := add
  neg := neg
  sub := sub
  mul := mul
  inv := inv
  decEq := inferInstance
  add_assoc a b c := by
    apply ext
    show ((a.val + b.val) % GOLDILOCKS_P + c.val) % GOLDILOCKS_P =
         (a.val + (b.val + c.val) % GOLDILOCKS_P) % GOLDILOCKS_P
    rw [Nat.add_mod ((a.val + b.val) % GOLDILOCKS_P), Nat.mod_mod, ← Nat.add_mod,
        Nat.add_mod a.val ((b.val + c.val) % GOLDILOCKS_P), Nat.mod_mod, ← Nat.add_mod,
        Nat.add_assoc]
  add_comm a b := by
    apply ext
    show (a.val + b.val) % GOLDILOCKS_P = (b.val + a.val) % GOLDILOCKS_P
    rw [Nat.add_comm]
  zero_add a := by
    apply ext
    show (0 + a.val) % GOLDILOCKS_P = a.val
    rw [Nat.zero_add, Nat.mod_eq_of_lt a.isLt]
  add_left_neg a := by
    apply ext
    show ((GOLDILOCKS_P - a.val) % GOLDILOCKS_P + a.val) % GOLDILOCKS_P = 0
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, Nat.sub_add_cancel (Nat.le_of_lt a.isLt),
        Nat.mod_self]
  sub_eq_add_neg _ _ := rfl
  mul_assoc a b c := by
    apply ext
    show ((a.val * b.val) % GOLDILOCKS_P * c.val) % GOLDILOCKS_P =
         (a.val * ((b.val * c.val) % GOLDILOCKS_P)) % GOLDILOCKS_P
    rw [Nat.mul_mod ((a.val * b.val) % GOLDILOCKS_P), Nat.mod_mod, ← Nat.mul_mod,
        Nat.mul_mod a.val ((b.val * c.val) % GOLDILOCKS_P), Nat.mod_mod, ← Nat.mul_mod,
        Nat.mul_assoc]
  mul_comm a b := by
    apply ext
    show (a.val * b.val) % GOLDILOCKS_P = (b.val * a.val) % GOLDILOCKS_P
    rw [Nat.mul_comm]
  one_mul a := by
    apply ext
    show (1 * a.val) % GOLDILOCKS_P = a.val
    rw [Nat.one_mul, Nat.mod_eq_of_lt a.isLt]
  left_distrib a b c := by
    apply ext
    show (a.val * ((b.val + c.val) % GOLDILOCKS_P)) % GOLDILOCKS_P =
         ((a.val * b.val) % GOLDILOCKS_P + (a.val * c.val) % GOLDILOCKS_P) % GOLDILOCKS_P
    rw [Nat.mul_mod a.val ((b.val + c.val) % GOLDILOCKS_P), Nat.mod_mod, ← Nat.mul_mod,
        Nat.mul_add, Nat.add_mod]
  zero_ne_one := by
    intro h
    have hv := congrArg GoldilocksF.val h
    exact absurd hv (by decide)
  mul_inv_cancel a ha := by
    apply ext
    show (a.val * powMod64 a.val (GOLDILOCKS_P - 2) GOLDILOCKS_P) % GOLDILOCKS_P = 1
    rw [powMod64_eq a.val (GOLDILOCKS_P - 2) GOLDILOCKS_P (by decide),
        Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
    have ha_pos : 0 < a.val := by
      by_cases h0 : a.val = 0
      · exact absurd (ext h0) ha
      · omega
    have hndvd : ¬ (GOLDILOCKS_P ∣ a.val) := by
      intro hd
      have := Nat.le_of_dvd ha_pos hd
      have := a.isLt
      omega
    have hpow : a.val * a.val ^ (GOLDILOCKS_P - 2) = a.val ^ (GOLDILOCKS_P - 1) := by
      have h1 : GOLDILOCKS_P - 1 = (GOLDILOCKS_P - 2) + 1 := by decide
      rw [h1, Nat.pow_succ, Nat.mul_comm]
    rw [hpow]
    exact fermat_little goldilocks_p_prime hndvd

/-- Symbolic enumeration of all `GOLDILOCKS_P` elements of `GoldilocksF`. -/
def allElems : List GoldilocksF :=
  (List.finRange GOLDILOCKS_P).map ofFp

private theorem nodup_map_inj {α β : Type} (l : List α) (f : α → β)
    (hl : l.Nodup) (hinj : ∀ x y, f x = f y → x = y) : (l.map f).Nodup := by
  induction l with
  | nil => simp
  | cons a t ih =>
    rw [List.nodup_cons] at hl
    simp only [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih hl.2⟩
    intro hmem
    rw [List.mem_map] at hmem
    rcases hmem with ⟨x, hxt, hfx⟩
    exact hl.1 (hinj x a hfx ▸ hxt)

private theorem nodup_finRange_aux : ∀ n : Nat, (List.finRange n).Nodup
  | 0 => by simp
  | n + 1 => by
    rw [List.finRange_succ, List.nodup_cons]
    refine ⟨?_, nodup_map_inj _ Fin.succ (nodup_finRange_aux n) (fun x y h => Fin.ext (by
      have := congrArg Fin.val h; simp at this; exact this))⟩
    intro hmem
    rw [List.mem_map] at hmem
    rcases hmem with ⟨x, _, hx⟩
    have := congrArg Fin.val hx
    simp at this

theorem allElems_nodup : allElems.Nodup :=
  nodup_map_inj _ _ (nodup_finRange_aux GOLDILOCKS_P) (fun _ _ h => Fin.ext (congrArg GoldilocksF.val h))

theorem allElems_complete (x : GoldilocksF) : x ∈ allElems := by
  unfold allElems
  rw [List.mem_map]
  exact ⟨toFp x, List.mem_finRange _, rfl⟩

theorem allElems_length : allElems.length = GOLDILOCKS_P := by
  unfold allElems
  rw [List.length_map, List.length_finRange]

instance : FiniteField GoldilocksF where
  elems := allElems
  elems_nodup := allElems_nodup
  elems_complete := allElems_complete

theorem fieldCard_GoldilocksF : fieldCard GoldilocksF = GOLDILOCKS_P :=
  allElems_length

/-- Cubic non-residue proof: `NR = 2` has NO cube root in `F_p`. -/
theorem nr_not_cube (r : GoldilocksF) : r * r * r ≠ two := by
  intro h
  have hval : (r.val ^ 3) % GOLDILOCKS_P = 2 := by
    have hv := congrArg GoldilocksF.val h
    change ((r.val * r.val) % GOLDILOCKS_P * r.val) % GOLDILOCKS_P = 2 at hv
    rw [Nat.mul_mod ((r.val * r.val) % GOLDILOCKS_P), Nat.mod_mod, ← Nat.mul_mod] at hv
    have h3 : r.val ^ 3 = r.val * r.val * r.val := by
      rw [Nat.pow_succ, Nat.pow_succ, Nat.pow_one]
    rwa [h3]
  have hr_ne0 : r.val ≠ 0 := by
    intro h0
    rw [h0] at hval
    have : (0 ^ 3) % GOLDILOCKS_P = 0 := by decide
    omega
  have hndvd : ¬ (GOLDILOCKS_P ∣ r.val) := by
    intro hd
    have := Nat.le_of_dvd (Nat.pos_of_ne_zero hr_ne0) hd
    have := r.isLt
    omega
  have hpow_eq : ∀ k, (r.val ^ 3) ^ k % GOLDILOCKS_P = 2 ^ k % GOLDILOCKS_P := by
    intro k
    induction k with
    | zero => simp
    | succ j ih =>
      have h2m : 2 % GOLDILOCKS_P = 2 := by decide
      rw [Nat.pow_succ (r.val ^ 3), Nat.pow_succ 2, Nat.mul_mod, ih, hval,
          Nat.mul_mod (2 ^ j) 2, h2m]
  have h3div : 3 * ((GOLDILOCKS_P - 1) / 3) = GOLDILOCKS_P - 1 := by decide
  have h2pow : 2 ^ ((GOLDILOCKS_P - 1) / 3) % GOLDILOCKS_P = 1 := by
    rw [← hpow_eq ((GOLDILOCKS_P - 1) / 3), ← Nat.pow_mul, h3div]
    exact fermat_little goldilocks_p_prime hndvd
  exact goldilocks_nr_witness h2pow

end GoldilocksF

/-! ### FlashProve Cubic Extension `GoldilocksE = F_p[X] / (X^3 - 2)` (`|E| = p^3`) -/

/-- FlashProve's cubic extension field `E = F_p[X] / (X^3 - 2)` (`blocks/field/field.h:78-109`). -/
structure GoldilocksE where
  c0 : GoldilocksF
  c1 : GoldilocksF
  c2 : GoldilocksF
  deriving DecidableEq

namespace GoldilocksE

theorem ext {a b : GoldilocksE} (h0 : a.c0 = b.c0) (h1 : a.c1 = b.c1) (h2 : a.c2 = b.c2) : a = b := by
  cases a; cases b; simp only at h0 h1 h2; subst h0 h1 h2; rfl

def zero : GoldilocksE := ⟨0, 0, 0⟩
def one : GoldilocksE := ⟨1, 0, 0⟩
def add (a b : GoldilocksE) : GoldilocksE := ⟨a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2⟩
def neg (a : GoldilocksE) : GoldilocksE := ⟨-a.c0, -a.c1, -a.c2⟩
def sub (a b : GoldilocksE) : GoldilocksE := add a (neg b)

/-- Multiplication in `F_p[X] / (X^3 - 2)` matching `blocks/field/field.h:108-109` 1-to-1. -/
def mul (a b : GoldilocksE) : GoldilocksE :=
  ⟨a.c0 * b.c0 + GoldilocksF.two * (a.c1 * b.c2 + a.c2 * b.c1),
   a.c0 * b.c1 + a.c1 * b.c0 + GoldilocksF.two * (a.c2 * b.c2),
   a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0⟩

/-- Cubic adjugate `adj(a) = (a0^2 - 2 a1 a2) + (2 a2^2 - a0 a1) X + (a1^2 - a0 a2) X^2`. -/
def adj (a : GoldilocksE) : GoldilocksE :=
  ⟨a.c0 * a.c0 - GoldilocksF.two * (a.c1 * a.c2),
   GoldilocksF.two * (a.c2 * a.c2) - a.c0 * a.c1,
   a.c1 * a.c1 - a.c0 * a.c2⟩

/-- Cubic norm `norm(a) = a0^3 + 2 a1^3 + 4 a2^3 - 6 a0 a1 a2`. -/
def norm (a : GoldilocksE) : GoldilocksF :=
  a.c0 * (a.c0 * a.c0 - GoldilocksF.two * (a.c1 * a.c2)) +
  GoldilocksF.two * (a.c1 * (a.c1 * a.c1 - a.c0 * a.c2) +
                     a.c2 * (GoldilocksF.two * (a.c2 * a.c2) - a.c0 * a.c1))

def inv (a : GoldilocksE) : GoldilocksE :=
  let nInv := Field.inv (norm a)
  let g := adj a
  ⟨g.c0 * nInv, g.c1 * nInv, g.c2 * nInv⟩

/-! #### `GoldilocksF` → `Int mod p` bridge for algebraic ring identities -/

private theorem gf_eq_of_int_mod {x y : GoldilocksF}
    (h : ((x.val : Int) - (y.val : Int)) % (GOLDILOCKS_P : Int) = 0) : x = y := by
  apply GoldilocksF.ext
  have hx : (x.val : Int) < GOLDILOCKS_P := Int.ofNat_lt.mpr x.isLt
  have hy : (y.val : Int) < GOLDILOCKS_P := Int.ofNat_lt.mpr y.isLt
  have hmod : ModP (x.val : Int) (y.val : Int) := (modP_iff_dvd _ _).mpr (Int.dvd_of_emod_eq_zero h)
  have heq : (x.val : Int) = (y.val : Int) := modP_eq_of_abs_lt hmod (by omega) (by omega)
  omega

private theorem gf_add_val (a b : GoldilocksF) : ((a + b).val : Int) % (GOLDILOCKS_P : Int) =
    ((a.val : Int) + (b.val : Int)) % (GOLDILOCKS_P : Int) := by
  change (((a.val + b.val) % GOLDILOCKS_P : Nat) : Int) % (GOLDILOCKS_P : Int) = _
  rw [Int.natCast_emod, Int.emod_emod, Int.natCast_add]

private theorem gf_mul_val (a b : GoldilocksF) : ((a * b).val : Int) % (GOLDILOCKS_P : Int) =
    ((a.val : Int) * (b.val : Int)) % (GOLDILOCKS_P : Int) := by
  change (((a.val * b.val) % GOLDILOCKS_P : Nat) : Int) % (GOLDILOCKS_P : Int) = _
  rw [Int.natCast_emod, Int.emod_emod, Int.natCast_mul]

private theorem gf_neg_val (a : GoldilocksF) : ((-a).val : Int) % (GOLDILOCKS_P : Int) =
    (-(a.val : Int)) % (GOLDILOCKS_P : Int) := by
  change (((GOLDILOCKS_P - a.val) % GOLDILOCKS_P : Nat) : Int) % (GOLDILOCKS_P : Int) = _
  rw [Int.natCast_emod, Int.emod_emod]
  have hsub : ((GOLDILOCKS_P - a.val : Nat) : Int) = (GOLDILOCKS_P : Int) - (a.val : Int) := by
    have := a.isLt; omega
  rw [hsub]
  have heq : (GOLDILOCKS_P : Int) - (a.val : Int) = -(a.val : Int) + (GOLDILOCKS_P : Int) * 1 := by omega
  rw [heq, Int.add_mul_emod_self_left]

private theorem gf_sub_val (a b : GoldilocksF) : ((a - b).val : Int) % (GOLDILOCKS_P : Int) =
    ((a.val : Int) - (b.val : Int)) % (GOLDILOCKS_P : Int) := by
  rw [Field.sub_eq_add_neg, gf_add_val, Int.add_emod, gf_neg_val, ← Int.add_emod]
  rfl

/-- Fundamental adjugate identity: `mul a (adj a) = ⟨norm a, 0, 0⟩`. -/
theorem mul_adj (a : GoldilocksE) : mul a (adj a) = ⟨norm a, 0, 0⟩ := by
  apply GoldilocksE.ext
  · rfl
  · apply gf_eq_of_int_mod
    have h0 : ((0 : GoldilocksF).val : Int) = 0 := rfl
    have h2 : (GoldilocksF.two.val : Int) = 2 := rfl
    rw [h0, Int.sub_zero]
    change ((a.c0 * (GoldilocksF.two * (a.c2 * a.c2) - a.c0 * a.c1) +
             a.c1 * (a.c0 * a.c0 - GoldilocksF.two * (a.c1 * a.c2)) +
             GoldilocksF.two * (a.c2 * (a.c1 * a.c1 - a.c0 * a.c2))).val : Int) % (GOLDILOCKS_P : Int) = 0
    simp only [gf_add_val, gf_sub_val, gf_mul_val, Int.add_emod, Int.sub_emod, Int.mul_emod, h2,
               Int.emod_emod]
    simp only [← Int.mul_emod, ← Int.sub_emod, ← Int.add_emod]
    have halg : ∀ x y z : Int,
        x * (2 * (z * z) - x * y) + y * (x * x - 2 * (y * z)) + 2 * (z * (y * y - x * z)) = 0 := by
      intro x y z
      rw [Int.mul_sub, Int.mul_sub, Int.mul_sub, Int.mul_sub]
      have t1 : x * (2 * (z * z)) = 2 * (z * (x * z)) := by ac_rfl
      have t2 : x * (x * y) = y * (x * x) := by ac_rfl
      have t3 : y * (2 * (y * z)) = 2 * (z * (y * y)) := by ac_rfl
      rw [t1, t2, t3]; omega
    rw [halg (a.c0.val : Int) (a.c1.val : Int) (a.c2.val : Int), Int.zero_emod]
  · apply gf_eq_of_int_mod
    have h0 : ((0 : GoldilocksF).val : Int) = 0 := rfl
    have h2 : (GoldilocksF.two.val : Int) = 2 := rfl
    rw [h0, Int.sub_zero]
    change ((a.c0 * (a.c1 * a.c1 - a.c0 * a.c2) +
             a.c1 * (GoldilocksF.two * (a.c2 * a.c2) - a.c0 * a.c1) +
             a.c2 * (a.c0 * a.c0 - GoldilocksF.two * (a.c1 * a.c2))).val : Int) % (GOLDILOCKS_P : Int) = 0
    simp only [gf_add_val, gf_sub_val, gf_mul_val, Int.add_emod, Int.sub_emod, Int.mul_emod, h2,
               Int.emod_emod]
    simp only [← Int.mul_emod, ← Int.sub_emod, ← Int.add_emod]
    have halg : ∀ x y z : Int,
        x * (y * y - x * z) + y * (2 * (z * z) - x * y) + z * (x * x - 2 * (y * z)) = 0 := by
      intro x y z
      rw [Int.mul_sub, Int.mul_sub, Int.mul_sub]
      have t1 : x * (y * y) = y * (x * y) := by ac_rfl
      have t2 : x * (x * z) = z * (x * x) := by ac_rfl
      have t3 : y * (2 * (z * z)) = z * (2 * (y * z)) := by ac_rfl
      rw [t1, t2, t3]; omega
    rw [halg (a.c0.val : Int) (a.c1.val : Int) (a.c2.val : Int), Int.zero_emod]

/-- Non-degeneracy of the cubic norm: `norm a = 0 → a = 0` (since `2` is not a cube in `F_p`). -/
theorem norm_eq_zero_iff (a : GoldilocksE) : norm a = 0 → a = zero := by
  intro hnorm
  by_cases hc2 : a.c2 = 0
  · have hsimpl : a.c0 * a.c0 * a.c0 + GoldilocksF.two * (a.c1 * a.c1 * a.c1) = 0 := by
      unfold norm at hnorm
      rw [hc2] at hnorm
      simp only [Field.mul_zero, Field.zero_mul, Field.sub_zero, Field.add_zero] at hnorm
      rw [← Field.mul_assoc a.c0 a.c0 a.c0, ← Field.mul_assoc a.c1 a.c1 a.c1] at hnorm
      exact hnorm
    by_cases hc1 : a.c1 = 0
    · rw [hc1, Field.zero_mul, Field.zero_mul, Field.mul_zero, Field.add_zero] at hsimpl
      have hc0 : a.c0 = 0 := by
        rcases Field.mul_eq_zero hsimpl with h1 | h2
        · rcases Field.mul_eq_zero h1 with h3 | h4 <;> assumption
        · exact h2
      exact GoldilocksE.ext hc0 hc1 hc2
    · exfalso
      let r : GoldilocksF := (-a.c0) * Field.inv a.c1
      apply GoldilocksF.nr_not_cube r
      have hr3 : r * r * r =
          (-(a.c0 * a.c0 * a.c0)) * (Field.inv a.c1 * Field.inv a.c1 * Field.inv a.c1) := by
        dsimp only [r]
        have hneg3 : (-a.c0) * (-a.c0) * (-a.c0) = -(a.c0 * a.c0 * a.c0) := by
          have hsq : (-a.c0) * (-a.c0) = a.c0 * a.c0 := by
            rw [Field.neg_mul, Field.mul_neg]
            apply Field.add_right_cancel (c := -(a.c0 * a.c0))
            rw [Field.add_left_neg, Field.add_right_neg]
          rw [hsq, Field.mul_neg]
        rw [← hneg3]
        let x := -a.c0
        let y := Field.inv a.c1
        change (x * y) * (x * y) * (x * y) = (x * x * x) * (y * y * y)
        calc
          (x * y) * (x * y) * (x * y)
              = ((x * y) * x) * y * (x * y) := by rw [← Field.mul_assoc (x * y) x y]
          _   = (x * (y * x)) * y * (x * y) := by rw [Field.mul_assoc x y x]
          _   = (x * (x * y)) * y * (x * y) := by rw [Field.mul_comm y x]
          _   = ((x * x) * y) * y * (x * y) := by rw [← Field.mul_assoc x x y]
          _   = (x * x) * (y * y) * (x * y) := by rw [Field.mul_assoc (x * x) y y]
          _   = ((x * x) * (y * y) * x) * y := by rw [← Field.mul_assoc _ x y]
          _   = ((x * x) * ((y * y) * x)) * y := by rw [Field.mul_assoc (x * x) (y * y) x]
          _   = ((x * x) * (x * (y * y))) * y := by rw [Field.mul_comm (y * y) x]
          _   = (((x * x) * x) * (y * y)) * y := by rw [← Field.mul_assoc (x * x) x (y * y)]
          _   = (x * x * x) * (y * y * y) := by rw [Field.mul_assoc (x * x * x) (y * y) y]
      have hcube : -(a.c0 * a.c0 * a.c0) = GoldilocksF.two * (a.c1 * a.c1 * a.c1) := by
        apply Field.add_left_cancel (a := a.c0 * a.c0 * a.c0)
        rw [Field.add_right_neg, hsimpl]
      rw [hr3, hcube, Field.mul_assoc]
      have hcancel : (a.c1 * a.c1 * a.c1) * (Field.inv a.c1 * Field.inv a.c1 * Field.inv a.c1) = 1 := by
        have h1 := Field.mul_inv_cancel a.c1 hc1
        calc
          (a.c1 * a.c1 * a.c1) * (Field.inv a.c1 * Field.inv a.c1 * Field.inv a.c1)
              = (a.c1 * a.c1) * (a.c1 * (Field.inv a.c1 * (Field.inv a.c1 * Field.inv a.c1))) := by
                  rw [Field.mul_assoc (a.c1 * a.c1) a.c1, Field.mul_assoc (Field.inv a.c1)]
          _   = (a.c1 * a.c1) * ((a.c1 * Field.inv a.c1) * (Field.inv a.c1 * Field.inv a.c1)) := by
                  rw [← Field.mul_assoc a.c1 (Field.inv a.c1)]
          _   = (a.c1 * a.c1) * (Field.inv a.c1 * Field.inv a.c1) := by
                  rw [h1, Field.one_mul]
          _   = a.c1 * (a.c1 * (Field.inv a.c1 * Field.inv a.c1)) := by
                  rw [Field.mul_assoc a.c1 a.c1]
          _   = a.c1 * ((a.c1 * Field.inv a.c1) * Field.inv a.c1) := by
                  rw [← Field.mul_assoc a.c1 (Field.inv a.c1)]
          _   = 1 := by rw [h1, Field.one_mul, h1]
      rw [hcancel, Field.mul_one]
  · exfalso
    let u : GoldilocksF := a.c1 * Field.inv a.c2
    let v : GoldilocksF := a.c0 * Field.inv a.c2
    have hc1_eq : a.c1 = u * a.c2 := by
      dsimp only [u]; rw [Field.mul_assoc, Field.mul_comm (Field.inv a.c2) a.c2,
                          Field.mul_inv_cancel a.c2 hc2, Field.mul_one]
    have hc0_eq : a.c0 = v * a.c2 := by
      dsimp only [v]; rw [Field.mul_assoc, Field.mul_comm (Field.inv a.c2) a.c2,
                          Field.mul_inv_cancel a.c2 hc2, Field.mul_one]
    let r1 : GoldilocksF := u * u - v
    let r0 : GoldilocksF := u * v - GoldilocksF.two
    by_cases hr1 : r1 = 0
    · have hv_eq : v = u * u := (Field.sub_eq_zero.mp hr1).symm
      have hfactor_norm :
          norm a = (a.c2 * a.c2 * a.c2) * ((u * u * u - GoldilocksF.two) * (u * u * u - GoldilocksF.two)) := by
        unfold norm
        rw [hc0_eq, hc1_eq, hv_eq]
        apply gf_eq_of_int_mod
        have h2 : (GoldilocksF.two.val : Int) = 2 := rfl
        simp only [gf_add_val, gf_sub_val, gf_mul_val, Int.add_emod, Int.sub_emod, Int.mul_emod, h2,
                   Int.emod_emod]
        simp only [← Int.mul_emod, ← Int.sub_emod, ← Int.add_emod]
        have halg : ∀ U C : Int,
            (U * U * C * (U * U * C * (U * U * C) - 2 * (U * C * C)) +
             2 * (U * C * (U * C * (U * C) - U * U * C * C) +
                  C * (2 * (C * C) - U * U * C * (U * C)))) -
            C * C * C * ((U * U * U - 2) * (U * U * U - 2)) = 0 := by
          intro U C
          let u2 := U * U
          let u3 := u2 * U
          let c2 := C * C
          let c3 := c2 * C
          have hA : U * U * C * (U * U * C * (U * U * C) - 2 * (U * C * C)) =
              u3 * u3 * c3 - 2 * u3 * c3 := by
            rw [Int.mul_sub]
            congr 1
            · dsimp only [u3, c3, c2, u2]; ac_rfl
            · dsimp only [u3, c3, c2, u2]; ac_rfl
          have hB : U * C * (U * C * (U * C) - U * U * C * C) = 0 := by
            have heq : U * C * (U * C) = U * U * C * C := by ac_rfl
            rw [heq, Int.sub_self, Int.mul_zero]
          have hC : C * (2 * (C * C) - U * U * C * (U * C)) = 2 * c3 - u3 * c3 := by
            rw [Int.mul_sub]
            congr 1
            · dsimp only [c3, c2]; ac_rfl
            · dsimp only [u3, u2, c3, c2]; ac_rfl
          have hD : C * C * C * ((U * U * U - 2) * (U * U * U - 2)) =
              u3 * u3 * c3 - 4 * u3 * c3 + 4 * c3 := by
            have hsq : (u3 - 2) * (u3 - 2) = u3 * u3 - 4 * u3 + 4 := by
              rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
            change c3 * ((u3 - 2) * (u3 - 2)) = u3 * u3 * c3 - 4 * u3 * c3 + 4 * c3
            rw [hsq, Int.mul_add, Int.mul_sub]
            have t1 : c3 * (u3 * u3) = u3 * u3 * c3 := by ac_rfl
            have t2 : c3 * (4 * u3) = 4 * (u3 * c3) := by ac_rfl
            have t3 : c3 * 4 = 4 * c3 := by ac_rfl
            have t4 : 2 * u3 * c3 = 2 * (u3 * c3) := by ac_rfl
            have t5 : 4 * u3 * c3 = 4 * (u3 * c3) := by ac_rfl
            omega
          have t6 : 2 * u3 * c3 = 2 * (u3 * c3) := by ac_rfl
          have t7 : 4 * u3 * c3 = 4 * (u3 * c3) := by ac_rfl
          rw [hA, hB, hC, hD, t6, t7]
          omega
        rw [halg (u.val : Int) (a.c2.val : Int), Int.zero_emod]
      rw [hfactor_norm] at hnorm
      rcases Field.mul_eq_zero hnorm with hc2_3 | hu3_sq
      · rcases Field.mul_eq_zero hc2_3 with hc2_2 | hc2_1
        · rcases Field.mul_eq_zero hc2_2 with h | h <;> exact hc2 h
        · exact hc2 hc2_1
      · rcases Field.mul_eq_zero hu3_sq with hu3 | hu3 <;>
          exact GoldilocksF.nr_not_cube u (Field.sub_eq_zero.mp hu3)
    · let w : GoldilocksF := (-r0) * Field.inv r1
      have hrw : r1 * w + r0 = 0 := by
        dsimp only [w]
        rw [← Field.mul_assoc, Field.mul_comm r1 (-r0), Field.mul_assoc,
            Field.mul_inv_cancel r1 hr1, Field.mul_one, Field.add_left_neg]
      have hfactor_norm :
          norm a = (a.c2 * a.c2 * a.c2) * ((r0 * r0 - u * r0 * r1) + v * (r1 * r1)) := by
        unfold norm
        rw [hc0_eq, hc1_eq]
        apply gf_eq_of_int_mod
        dsimp only [r0, r1]
        have h2 : (GoldilocksF.two.val : Int) = 2 := rfl
        simp only [gf_add_val, gf_sub_val, gf_mul_val, Int.add_emod, Int.sub_emod, Int.mul_emod, h2,
                   Int.emod_emod]
        simp only [← Int.mul_emod, ← Int.sub_emod, ← Int.add_emod]
        have halg : ∀ U V C : Int,
            (V * C * (V * C * (V * C) - 2 * (U * C * C)) +
             2 * (U * C * (U * C * (U * C) - V * C * C) +
                  C * (2 * (C * C) - V * C * (U * C)))) -
            C * C * C * (((U * V - 2) * (U * V - 2) - U * (U * V - 2) * (U * U - V)) +
                         V * ((U * U - V) * (U * U - V))) = 0 := by
          intro U V C
          let c3 := C * C * C
          have hLHS :
              V * C * (V * C * (V * C) - 2 * (U * C * C)) +
              2 * (U * C * (U * C * (U * C) - V * C * C) +
                   C * (2 * (C * C) - V * C * (U * C))) =
              c3 * (V * V * V + 2 * (U * U * U) + 4 - 6 * (U * V)) := by
            simp only [Int.mul_sub, Int.mul_add]
            have t1 : V * C * (V * C * (V * C)) = c3 * (V * V * V) := by dsimp only [c3]; ac_rfl
            have t2 : V * C * (2 * (U * C * C)) = 2 * (c3 * (U * V)) := by dsimp only [c3]; ac_rfl
            have t3 : U * C * (U * C * (U * C)) = c3 * (U * U * U) := by dsimp only [c3]; ac_rfl
            have t4 : U * C * (V * C * C) = c3 * (U * V) := by dsimp only [c3]; ac_rfl
            have t5 : C * (2 * (C * C)) = 2 * c3 := by dsimp only [c3]; ac_rfl
            have t6 : C * (V * C * (U * C)) = c3 * (U * V) := by dsimp only [c3]; ac_rfl
            have t7 : c3 * (2 * (U * U * U)) = 2 * (c3 * (U * U * U)) := by ac_rfl
            have t8 : c3 * 4 = 4 * c3 := by ac_rfl
            have t9 : c3 * (6 * (U * V)) = 6 * (c3 * (U * V)) := by ac_rfl
            rw [t1, t2, t3, t4, t5, t6, t7, t8, t9]
            omega
          have hRHS :
              ((U * V - 2) * (U * V - 2) - U * (U * V - 2) * (U * U - V)) +
              V * ((U * U - V) * (U * U - V)) =
              V * V * V + 2 * (U * U * U) + 4 - 6 * (U * V) := by
            let uv := U * V
            let u2 := U * U
            let u3 := u2 * U
            have p1 : (uv - 2) * (uv - 2) = uv * uv - 4 * uv + 4 := by
              simp only [Int.sub_mul, Int.mul_sub]; omega
            have p2 : U * (uv - 2) * (u2 - V) = u2 * u2 * V - uv * uv - 2 * u3 + 2 * uv := by
              simp only [Int.mul_sub, Int.sub_mul]
              have s1 : U * uv * u2 = u2 * u2 * V := by dsimp only [uv, u2]; ac_rfl
              have s2 : U * uv * V = uv * uv := by dsimp only [uv]; ac_rfl
              have s3 : U * 2 * u2 = 2 * u3 := by dsimp only [u3, u2]; ac_rfl
              have s4 : U * 2 * V = 2 * uv := by dsimp only [uv]; ac_rfl
              rw [s1, s2, s3, s4]; omega
            have p3 : V * ((u2 - V) * (u2 - V)) = u2 * u2 * V - 2 * (uv * uv) + V * V * V := by
              simp only [Int.sub_mul, Int.mul_sub]
              have s1 : V * (u2 * u2) = u2 * u2 * V := by ac_rfl
              have s2 : V * (u2 * V) = uv * uv := by dsimp only [uv, u2]; ac_rfl
              have s3 : V * (V * u2) = uv * uv := by dsimp only [uv, u2]; ac_rfl
              have s4 : V * (V * V) = V * V * V := by ac_rfl
              rw [s1, s2, s3, s4]; omega
            change ((uv - 2) * (uv - 2) - U * (uv - 2) * (u2 - V)) + V * ((u2 - V) * (u2 - V)) =
                   V * V * V + 2 * u3 + 4 - 6 * uv
            rw [p1, p2, p3]; omega
          rw [hLHS, hRHS]
          change c3 * (V * V * V + 2 * (U * U * U) + 4 - 6 * (U * V)) -
                 c3 * (V * V * V + 2 * (U * U * U) + 4 - 6 * (U * V)) = 0
          omega
        rw [halg (u.val : Int) (v.val : Int) (a.c2.val : Int), Int.zero_emod]
      rw [hfactor_norm] at hnorm
      have hquad0 : (r0 * r0 - u * r0 * r1) + v * (r1 * r1) = 0 := by
        rcases Field.mul_eq_zero hnorm with hc2_3 | hq
        · exfalso
          rcases Field.mul_eq_zero hc2_3 with hc2_2 | hc2_1
          · rcases Field.mul_eq_zero hc2_2 with h | h <;> exact hc2 h
          · exact hc2 hc2_1
        · exact hq
      have hw_quad : w * w + u * w + v = 0 := by
        have hmul : (r1 * r1) * (w * w + u * w + v) = (r0 * r0 - u * r0 * r1) + v * (r1 * r1) := by
          have hrw' : r1 * w = -r0 := by
            apply Field.add_right_cancel (c := r0)
            rw [hrw, Field.add_left_neg]
          rw [Field.left_distrib, Field.left_distrib]
          have t1 : (r1 * r1) * (w * w) = r0 * r0 := by
            calc
              (r1 * r1) * (w * w) = (r1 * w) * (r1 * w) := by
                    rw [Field.mul_assoc r1 r1, ← Field.mul_assoc r1 w w, Field.mul_comm r1 w,
                        Field.mul_assoc w r1 w, ← Field.mul_assoc r1 w (r1 * w),
                        Field.mul_comm r1 w]
              _ = (-r0) * (-r0) := by rw [hrw']
              _ = r0 * r0 := by
                    rw [Field.neg_mul, Field.mul_neg]
                    apply Field.add_right_cancel (c := -(r0 * r0))
                    rw [Field.add_left_neg, Field.add_right_neg]
          have t2 : (r1 * r1) * (u * w) = -(u * r0 * r1) := by
            calc
              (r1 * r1) * (u * w) = u * (r1 * w) * r1 := by
                    rw [Field.mul_assoc r1 r1, ← Field.mul_assoc r1 u w, Field.mul_comm r1 u,
                        Field.mul_assoc u r1 w, ← Field.mul_assoc r1 u (r1 * w),
                        Field.mul_comm r1 u, Field.mul_assoc u r1 (r1 * w),
                        Field.mul_comm r1 (r1 * w), ← Field.mul_assoc u (r1 * w) r1]
              _ = u * (-r0) * r1 := by rw [hrw']
              _ = -(u * r0 * r1) := by rw [Field.mul_neg, Field.neg_mul]
          have t3 : (r1 * r1) * v = v * (r1 * r1) := Field.mul_comm _ _
          rw [t1, t2, t3, Field.sub_eq_add_neg]
        rw [hquad0] at hmul
        rcases Field.mul_eq_zero hmul with hr1sq | hwq
        · rcases Field.mul_eq_zero hr1sq with h | h <;> exact absurd h hr1
        · exact hwq
      apply GoldilocksF.nr_not_cube w
      have hw3_id : w * w * w - GoldilocksF.two = (w - u) * (w * w + u * w + v) + (r1 * w + r0) := by
        apply gf_eq_of_int_mod
        dsimp only [r1, r0]
        have h2 : (GoldilocksF.two.val : Int) = 2 := rfl
        simp only [gf_add_val, gf_sub_val, gf_mul_val, Int.add_emod, Int.sub_emod, Int.mul_emod, h2,
                   Int.emod_emod]
        simp only [← Int.mul_emod, ← Int.sub_emod, ← Int.add_emod]
        have halg : ∀ W U V : Int,
            (W * W * W - 2) - ((W - U) * (W * W + U * W + V) + ((U * U - V) * W + (U * V - 2))) = 0 := by
          intro W U V
          rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add, Int.sub_mul]
          have s0 : W * (W * W) = W * W * W := by ac_rfl
          have s1 : W * (U * W) = U * (W * W) := by ac_rfl
          have s2 : U * (U * W) = U * U * W := by ac_rfl
          have s3 : W * V = V * W := by ac_rfl
          rw [s0, s1, s2, s3]
          omega
        rw [halg (w.val : Int) (u.val : Int) (v.val : Int), Int.zero_emod]
      rw [hw_quad, hrw, Field.mul_zero, Field.add_zero] at hw3_id
      exact Field.sub_eq_zero.mp hw3_id

private theorem mul_assoc_aux (a b c : GoldilocksE) : mul (mul a b) c = mul a (mul b c) := by
  apply GoldilocksE.ext <;> apply gf_eq_of_int_mod <;>
  · have h2 : (GoldilocksF.two.val : Int) = 2 := rfl
    simp only [mul, gf_add_val, gf_mul_val, Int.sub_emod, Int.add_emod, Int.mul_emod,
               h2, Int.emod_emod]
    simp only [← Int.mul_emod, ← Int.add_emod, ← Int.sub_emod]
    have halg : ∀ a0 a1 a2 b0 b1 b2 c0 c1 c2 : Int,
        (((a0 * b0 + 2 * (a1 * b2 + a2 * b1)) * c0 +
          2 * ((a0 * b1 + a1 * b0 + 2 * (a2 * b2)) * c2 + (a0 * b2 + a1 * b1 + a2 * b0) * c1)) -
         (a0 * (b0 * c0 + 2 * (b1 * c2 + b2 * c1)) +
          2 * (a1 * (b0 * c2 + b1 * c1 + b2 * c0) + a2 * (b0 * c1 + b1 * c0 + 2 * (b2 * c2)))) = 0) ∧
        (((a0 * b0 + 2 * (a1 * b2 + a2 * b1)) * c1 +
          (a0 * b1 + a1 * b0 + 2 * (a2 * b2)) * c0 +
          2 * ((a0 * b2 + a1 * b1 + a2 * b0) * c2)) -
         (a0 * (b0 * c1 + b1 * c0 + 2 * (b2 * c2)) +
          a1 * (b0 * c0 + 2 * (b1 * c2 + b2 * c1)) +
          2 * (a2 * (b0 * c2 + b1 * c1 + b2 * c0))) = 0) ∧
        (((a0 * b0 + 2 * (a1 * b2 + a2 * b1)) * c2 +
          (a0 * b1 + a1 * b0 + 2 * (a2 * b2)) * c1 +
          (a0 * b2 + a1 * b1 + a2 * b0) * c0) -
         (a0 * (b0 * c2 + b1 * c1 + b2 * c0) +
          a1 * (b0 * c1 + b1 * c0 + 2 * (b2 * c2)) +
          a2 * (b0 * c0 + 2 * (b1 * c2 + b2 * c1))) = 0) := by
      intro a0 a1 a2 b0 b1 b2 c0 c1 c2
      refine ⟨?_, ?_, ?_⟩
      · simp only [Int.add_mul, Int.mul_add]
        have t1 : a0 * b0 * c0 = a0 * (b0 * c0) := by ac_rfl
        have t2 : 2 * (a1 * b2) * c0 = 2 * (a1 * (b2 * c0)) := by ac_rfl
        have t3 : 2 * (a2 * b1) * c0 = 2 * (a2 * (b1 * c0)) := by ac_rfl
        have t4 : 2 * (a0 * b1 * c2) = a0 * (2 * (b1 * c2)) := by ac_rfl
        have t5 : 2 * (a1 * b0 * c2) = 2 * (a1 * (b0 * c2)) := by ac_rfl
        have t6 : 2 * (2 * (a2 * b2) * c2) = 2 * (a2 * (2 * (b2 * c2))) := by ac_rfl
        have t7 : 2 * (a0 * b2 * c1) = a0 * (2 * (b2 * c1)) := by ac_rfl
        have t8 : 2 * (a1 * b1 * c1) = 2 * (a1 * (b1 * c1)) := by ac_rfl
        have t9 : 2 * (a2 * b0 * c1) = 2 * (a2 * (b0 * c1)) := by ac_rfl
        rw [t1, t2, t3, t4, t5, t6, t7, t8, t9]; omega
      · simp only [Int.add_mul, Int.mul_add]
        have t1 : a0 * b0 * c1 = a0 * (b0 * c1) := by ac_rfl
        have t2 : 2 * (a1 * b2) * c1 = a1 * (2 * (b2 * c1)) := by ac_rfl
        have t3 : 2 * (a2 * b1) * c1 = 2 * (a2 * (b1 * c1)) := by ac_rfl
        have t4 : a0 * b1 * c0 = a0 * (b1 * c0) := by ac_rfl
        have t5 : a1 * b0 * c0 = a1 * (b0 * c0) := by ac_rfl
        have t6 : 2 * (a2 * b2) * c0 = 2 * (a2 * (b2 * c0)) := by ac_rfl
        have t7 : 2 * (a0 * b2 * c2) = a0 * (2 * (b2 * c2)) := by ac_rfl
        have t8 : 2 * (a1 * b1 * c2) = a1 * (2 * (b1 * c2)) := by ac_rfl
        have t9 : 2 * (a2 * b0 * c2) = 2 * (a2 * (b0 * c2)) := by ac_rfl
        rw [t1, t2, t3, t4, t5, t6, t7, t8, t9]; omega
      · simp only [Int.add_mul, Int.mul_add]
        have t1 : a0 * b0 * c2 = a0 * (b0 * c2) := by ac_rfl
        have t2 : 2 * (a1 * b2) * c2 = a1 * (2 * (b2 * c2)) := by ac_rfl
        have t3 : 2 * (a2 * b1) * c2 = a2 * (2 * (b1 * c2)) := by ac_rfl
        have t4 : a0 * b1 * c1 = a0 * (b1 * c1) := by ac_rfl
        have t5 : a1 * b0 * c1 = a1 * (b0 * c1) := by ac_rfl
        have t6 : 2 * (a2 * b2) * c1 = a2 * (2 * (b2 * c1)) := by ac_rfl
        have t7 : a0 * b2 * c0 = a0 * (b2 * c0) := by ac_rfl
        have t8 : a1 * b1 * c0 = a1 * (b1 * c0) := by ac_rfl
        have t9 : a2 * b0 * c0 = a2 * (b0 * c0) := by ac_rfl
        rw [t1, t2, t3, t4, t5, t6, t7, t8, t9]; omega
    have h := halg a.c0.val a.c1.val a.c2.val b.c0.val b.c1.val b.c2.val c.c0.val c.c1.val c.c2.val
    first | (rw [h.1, Int.zero_emod]) | (rw [h.2.1, Int.zero_emod]) | (rw [h.2.2, Int.zero_emod])

private theorem left_distrib_aux (a b c : GoldilocksE) : mul a (add b c) = add (mul a b) (mul a c) := by
  apply GoldilocksE.ext <;> apply gf_eq_of_int_mod <;>
  · have h2 : (GoldilocksF.two.val : Int) = 2 := rfl
    simp only [mul, add, gf_add_val, gf_mul_val, Int.sub_emod, Int.add_emod, Int.mul_emod,
               h2, Int.emod_emod]
    simp only [← Int.mul_emod, ← Int.add_emod, ← Int.sub_emod]
    have halg : ∀ a0 a1 a2 b0 b1 b2 c0 c1 c2 : Int,
        ((a0 * (b0 + c0) + 2 * (a1 * (b2 + c2) + a2 * (b1 + c1))) -
         ((a0 * b0 + 2 * (a1 * b2 + a2 * b1)) + (a0 * c0 + 2 * (a1 * c2 + a2 * c1))) = 0) ∧
        ((a0 * (b1 + c1) + a1 * (b0 + c0) + 2 * (a2 * (b2 + c2))) -
         ((a0 * b1 + a1 * b0 + 2 * (a2 * b2)) + (a0 * c1 + a1 * c0 + 2 * (a2 * c2))) = 0) ∧
        ((a0 * (b2 + c2) + a1 * (b1 + c1) + a2 * (b0 + c0)) -
         ((a0 * b2 + a1 * b1 + a2 * b0) + (a0 * c2 + a1 * c1 + a2 * c0)) = 0) := by
      intro a0 a1 a2 b0 b1 b2 c0 c1 c2
      refine ⟨?_, ?_, ?_⟩ <;> (simp only [Int.mul_add]; omega)
    have h := halg a.c0.val a.c1.val a.c2.val b.c0.val b.c1.val b.c2.val c.c0.val c.c1.val c.c2.val
    first | (rw [h.1, Int.zero_emod]) | (rw [h.2.1, Int.zero_emod]) | (rw [h.2.2, Int.zero_emod])

private theorem one_mul_aux (a : GoldilocksE) : mul one a = a := by
  apply GoldilocksE.ext <;>
    simp [one, mul, Field.one_mul, Field.zero_mul, Field.mul_zero, Field.add_zero]

instance : Field GoldilocksE where
  zero := zero
  one := one
  add := add
  neg := neg
  sub := sub
  mul := mul
  inv := inv
  decEq := inferInstance
  add_assoc a b c := GoldilocksE.ext (Field.add_assoc _ _ _) (Field.add_assoc _ _ _) (Field.add_assoc _ _ _)
  add_comm a b := GoldilocksE.ext (Field.add_comm _ _) (Field.add_comm _ _) (Field.add_comm _ _)
  zero_add a := GoldilocksE.ext (Field.zero_add _) (Field.zero_add _) (Field.zero_add _)
  add_left_neg a := GoldilocksE.ext (Field.add_left_neg _) (Field.add_left_neg _) (Field.add_left_neg _)
  sub_eq_add_neg _ _ := rfl
  mul_assoc := mul_assoc_aux
  mul_comm a b := by
    apply GoldilocksE.ext
    · change a.c0 * b.c0 + GoldilocksF.two * (a.c1 * b.c2 + a.c2 * b.c1) =
             b.c0 * a.c0 + GoldilocksF.two * (b.c1 * a.c2 + b.c2 * a.c1)
      rw [Field.mul_comm a.c0 b.c0, Field.add_comm (a.c1 * b.c2), Field.mul_comm a.c2 b.c1,
          Field.mul_comm a.c1 b.c2]
    · change a.c0 * b.c1 + a.c1 * b.c0 + GoldilocksF.two * (a.c2 * b.c2) =
             b.c0 * a.c1 + b.c1 * a.c0 + GoldilocksF.two * (b.c2 * a.c2)
      rw [Field.add_comm (a.c0 * b.c1), Field.mul_comm a.c1 b.c0, Field.mul_comm a.c0 b.c1,
          Field.mul_comm a.c2 b.c2]
    · change a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0 =
             b.c0 * a.c2 + b.c1 * a.c1 + b.c2 * a.c0
      rw [Field.mul_comm a.c0 b.c2, Field.mul_comm a.c1 b.c1, Field.mul_comm a.c2 b.c0,
          Field.add_assoc (b.c2 * a.c0), Field.add_comm (b.c2 * a.c0),
          Field.add_comm (b.c1 * a.c1), Field.add_assoc (b.c0 * a.c2)]
  one_mul := one_mul_aux
  left_distrib := left_distrib_aux
  zero_ne_one := by
    intro h
    have h0 : (0 : GoldilocksF) = 1 := congrArg GoldilocksE.c0 h
    exact Field.zero_ne_one h0
  mul_inv_cancel a ha := by
    have hnz : norm a ≠ 0 := fun h0 => ha (norm_eq_zero_iff a h0)
    have hadj := mul_adj a
    have h0 := congrArg GoldilocksE.c0 hadj
    have h1 := congrArg GoldilocksE.c1 hadj
    have h2 := congrArg GoldilocksE.c2 hadj
    change a.c0 * (adj a).c0 + GoldilocksF.two * (a.c1 * (adj a).c2 + a.c2 * (adj a).c1) = norm a at h0
    change a.c0 * (adj a).c1 + a.c1 * (adj a).c0 + GoldilocksF.two * (a.c2 * (adj a).c2) = 0 at h1
    change a.c0 * (adj a).c2 + a.c1 * (adj a).c1 + a.c2 * (adj a).c0 = 0 at h2
    let nInv := Field.inv (norm a)
    apply GoldilocksE.ext
    · change a.c0 * ((adj a).c0 * nInv) +
        GoldilocksF.two * (a.c1 * ((adj a).c2 * nInv) + a.c2 * ((adj a).c1 * nInv)) = 1
      have hfactor :
          a.c0 * ((adj a).c0 * nInv) +
          GoldilocksF.two * (a.c1 * ((adj a).c2 * nInv) + a.c2 * ((adj a).c1 * nInv)) =
          (a.c0 * (adj a).c0 + GoldilocksF.two * (a.c1 * (adj a).c2 + a.c2 * (adj a).c1)) * nInv := by
        rw [Field.right_distrib, Field.mul_assoc a.c0, Field.mul_assoc GoldilocksF.two,
            Field.right_distrib, Field.mul_assoc a.c1, Field.mul_assoc a.c2]
      rw [hfactor, h0]
      exact Field.mul_inv_cancel (norm a) hnz
    · change a.c0 * ((adj a).c1 * nInv) + a.c1 * ((adj a).c0 * nInv) +
        GoldilocksF.two * (a.c2 * ((adj a).c2 * nInv)) = 0
      have hfactor :
          a.c0 * ((adj a).c1 * nInv) + a.c1 * ((adj a).c0 * nInv) +
          GoldilocksF.two * (a.c2 * ((adj a).c2 * nInv)) =
          (a.c0 * (adj a).c1 + a.c1 * (adj a).c0 + GoldilocksF.two * (a.c2 * (adj a).c2)) * nInv := by
        rw [Field.right_distrib, Field.right_distrib, Field.mul_assoc a.c0, Field.mul_assoc a.c1,
            Field.mul_assoc GoldilocksF.two, Field.mul_assoc a.c2]
      rw [hfactor, h1, Field.zero_mul]
    · change a.c0 * ((adj a).c2 * nInv) + a.c1 * ((adj a).c1 * nInv) +
        a.c2 * ((adj a).c0 * nInv) = 0
      have hfactor :
          a.c0 * ((adj a).c2 * nInv) + a.c1 * ((adj a).c1 * nInv) +
          a.c2 * ((adj a).c0 * nInv) =
          (a.c0 * (adj a).c2 + a.c1 * (adj a).c1 + a.c2 * (adj a).c0) * nInv := by
        rw [Field.right_distrib, Field.right_distrib, Field.mul_assoc a.c0, Field.mul_assoc a.c1,
            Field.mul_assoc a.c2]
      rw [hfactor, h2, Field.zero_mul]

/-- Symbolic finite enumeration of all `p^3` elements of `GoldilocksE` (never materialized!). -/
def allElems : List GoldilocksE :=
  GoldilocksF.allElems.flatMap (fun c0 =>
    GoldilocksF.allElems.flatMap (fun c1 =>
      GoldilocksF.allElems.map (fun c2 => ⟨c0, c1, c2⟩)))

private theorem nodup_flatMap_inj {α β : Type} (l : List α) (f : α → List β)
    (hl : l.Nodup) (hf : ∀ a ∈ l, (f a).Nodup)
    (hdisj : ∀ a1 ∈ l, ∀ a2 ∈ l, a1 ≠ a2 → ∀ b, b ∈ f a1 → b ∉ f a2) :
    (l.flatMap f).Nodup := by
  induction l with
  | nil => simp
  | cons a t ih =>
    rw [List.nodup_cons] at hl
    simp only [List.flatMap_cons]
    rw [List.nodup_append]
    refine ⟨hf a (List.mem_cons_self ..), ?_, ?_⟩
    · exact ih hl.2 (fun x hx => hf x (List.mem_cons_of_mem _ hx))
        (fun a1 h1 a2 h2 => hdisj a1 (List.mem_cons_of_mem _ h1) a2 (List.mem_cons_of_mem _ h2))
    · intro b hb1 b' hb2 hEq
      subst hEq
      rw [List.mem_flatMap] at hb2
      rcases hb2 with ⟨a2, ha2t, hba2⟩
      have hne : a ≠ a2 := fun h => hl.1 (h ▸ ha2t)
      exact hdisj a (List.mem_cons_self ..) a2 (List.mem_cons_of_mem _ ha2t) hne b hb1 hba2

private theorem nodup_map_inj {α β : Type} (l : List α) (f : α → β)
    (hl : l.Nodup) (hinj : ∀ x y, f x = f y → x = y) : (l.map f).Nodup := by
  induction l with
  | nil => simp
  | cons a t ih =>
    rw [List.nodup_cons] at hl
    simp only [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih hl.2⟩
    intro hmem
    rw [List.mem_map] at hmem
    rcases hmem with ⟨x, hxt, hfx⟩
    exact hl.1 (hinj x a hfx ▸ hxt)

theorem allElems_nodup : allElems.Nodup := by
  unfold allElems
  apply nodup_flatMap_inj _ _ GoldilocksF.allElems_nodup
  · intro c0 _
    apply nodup_flatMap_inj _ _ GoldilocksF.allElems_nodup
    · intro c1 _
      exact nodup_map_inj _ _ GoldilocksF.allElems_nodup (fun _ _ h => congrArg GoldilocksE.c2 h)
    · intro c1 _ c1' _ hne b hb1 hb2
      rw [List.mem_map] at hb1 hb2
      rcases hb1 with ⟨_, _, rfl⟩
      rcases hb2 with ⟨_, _, heq⟩
      exact hne (congrArg GoldilocksE.c1 heq).symm
  · intro c0 _ c0' _ hne b hb1 hb2
    rw [List.mem_flatMap] at hb1 hb2
    rcases hb1 with ⟨_, _, hb1'⟩
    rcases hb2 with ⟨_, _, hb2'⟩
    rw [List.mem_map] at hb1' hb2'
    rcases hb1' with ⟨_, _, rfl⟩
    rcases hb2' with ⟨_, _, heq⟩
    exact hne (congrArg GoldilocksE.c0 heq).symm

theorem allElems_complete (x : GoldilocksE) : x ∈ allElems := by
  unfold allElems
  rw [List.mem_flatMap]
  refine ⟨x.c0, GoldilocksF.allElems_complete x.c0, ?_⟩
  rw [List.mem_flatMap]
  refine ⟨x.c1, GoldilocksF.allElems_complete x.c1, ?_⟩
  rw [List.mem_map]
  exact ⟨x.c2, GoldilocksF.allElems_complete x.c2, rfl⟩

private theorem sum_map_const {α : Type} (l : List α) (c : Nat) :
    (l.map (fun _ => c)).sum = l.length * c := by
  induction l with
  | nil => simp
  | cons _ t ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Nat.succ_mul]; omega

theorem allElems_length : allElems.length = GOLDILOCKS_P ^ 3 := by
  unfold allElems
  rw [List.length_flatMap]
  have hinner : ∀ c0 : GoldilocksF,
      (GoldilocksF.allElems.flatMap (fun c1 =>
        GoldilocksF.allElems.map (fun c2 => GoldilocksE.mk c0 c1 c2))).length =
      GOLDILOCKS_P * GOLDILOCKS_P := by
    intro c0
    rw [List.length_flatMap]
    have hmap : GoldilocksF.allElems.map (fun c1 =>
        (GoldilocksF.allElems.map (fun c2 => GoldilocksE.mk c0 c1 c2)).length) =
        GoldilocksF.allElems.map (fun _ => GOLDILOCKS_P) := by
      apply List.map_congr_left
      intro c1 _
      rw [List.length_map, GoldilocksF.allElems_length]
    rw [hmap, sum_map_const, GoldilocksF.allElems_length]
  have houter : GoldilocksF.allElems.map (fun c0 =>
      (GoldilocksF.allElems.flatMap (fun c1 =>
        GoldilocksF.allElems.map (fun c2 => GoldilocksE.mk c0 c1 c2))).length) =
      GoldilocksF.allElems.map (fun _ => GOLDILOCKS_P * GOLDILOCKS_P) := by
    apply List.map_congr_left
    intro c0 _
    exact hinner c0
  rw [houter, sum_map_const, GoldilocksF.allElems_length]
  rw [Nat.pow_succ, Nat.pow_succ, Nat.pow_one, Nat.mul_assoc]

instance : FiniteField GoldilocksE where
  elems := allElems
  elems_nodup := allElems_nodup
  elems_complete := allElems_complete

theorem fieldCard_GoldilocksE : fieldCard GoldilocksE = GOLDILOCKS_P ^ 3 :=
  allElems_length

end GoldilocksE

end SNARKLens
