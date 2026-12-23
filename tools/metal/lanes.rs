//! Stable Rust subset of the lane operations used by the CPU renderer, its random numbers and the search in names.
//! Keep lane order, comparisons (including NaNs) and mask bits identical to std::simd.
#![allow(non_camel_case_types)]
use std::array::from_fn;
use std::ops::{Add, AddAssign, BitAnd, BitOr, BitXor, BitXorAssign, Div, Mul, MulAssign, Neg, Not, Shl, Shr, Sub};

pub(super) type f32x8 = Lanes<8, f32>;
pub(super) type f64x2 = Lanes<2>;
pub(super) type f64x4 = Lanes<4>;
pub(super) type u32x8 = Lanes<8, u32>;
pub(super) type u8x32 = Lanes<32, u8>;

#[derive(Clone, Copy)]
pub(super) struct Lanes<const N: usize, T = f64>([T; N]);

#[derive(Clone, Copy)]
pub(super) struct Mask<const N: usize>([bool; N]);

impl<const N: usize> Lanes<N> {
    pub(super) fn abs(self) -> Self { Self(self.0.map(f64::abs)) }
    pub(super) fn sqrt(self) -> Self { Self(self.0.map(f64::sqrt)) }
    pub(super) fn floor(self) -> Self { Self(self.0.map(f64::floor)) }
}

impl<const N: usize> Lanes<N, f32> {
    pub(super) fn sqrt(self) -> Self { Self(self.0.map(f32::sqrt)) }
}

impl<const N: usize, T: Copy + PartialOrd> Lanes<N, T> {
    // Repeating [x; N] can emit memset_pattern16 calls inside the BVH walk on arm64.
    pub(super) fn splat(x: T) -> Self { Self(from_fn(|_| x)) }
    pub(super) fn from_array(xs: [T; N]) -> Self { Self(xs) }
    pub(super) fn to_array(self) -> [T; N] { self.0 }
    pub(super) fn simd_eq(self, b: Self) -> Mask<N> { Mask(from_fn(|i| self.0[i] == b.0[i])) }
    pub(super) fn simd_ne(self, b: Self) -> Mask<N> { Mask(from_fn(|i| self.0[i] != b.0[i])) }
    pub(super) fn simd_lt(self, b: Self) -> Mask<N> { Mask(from_fn(|i| self.0[i] < b.0[i])) }
    pub(super) fn simd_le(self, b: Self) -> Mask<N> { Mask(from_fn(|i| self.0[i] <= b.0[i])) }
    pub(super) fn simd_gt(self, b: Self) -> Mask<N> { b.simd_lt(self) }
    pub(super) fn simd_ge(self, b: Self) -> Mask<N> { b.simd_le(self) }
}

impl<const N: usize> Mask<N> {
    pub(super) fn to_bitmask(self) -> u64 {
        self.0.iter().enumerate().fold(0, |bits, (i, &v)| bits | ((v as u64) << i))
    }
    pub(super) fn select<T: Copy>(self, yes: Lanes<N, T>, no: Lanes<N, T>) -> Lanes<N, T> {
        Lanes(from_fn(|i| if self.0[i] { yes.0[i] } else { no.0[i] }))
    }
}

macro_rules! binary {
    ($trait:ident, $method:ident, $($ty:ty => $op:ident),+) => {$(
        impl<const N: usize> $trait for Lanes<N, $ty> {
            type Output = Self;
            fn $method(self, b: Self) -> Self { Self(from_fn(|i| self.0[i].$op(b.0[i]))) }
        }
    )+};
}
// Like portable SIMD, the sampler wraps even with overflow checks enabled.
binary!(Add, add, f32 => add, f64 => add, u32 => wrapping_add);
binary!(Sub, sub, f32 => sub, f64 => sub);
binary!(Mul, mul, f32 => mul, f64 => mul, u32 => wrapping_mul);
binary!(Div, div, f32 => div, f64 => div);
binary!(BitAnd, bitand, u32 => bitand);
binary!(BitOr, bitor, u32 => bitor);
binary!(BitXor, bitxor, u32 => bitxor);
binary!(Shl, shl, u32 => wrapping_shl);
binary!(Shr, shr, u32 => wrapping_shr);

macro_rules! assign {
    ($trait:ident, $method:ident, $of:ident, $op:tt) => {
        impl<const N: usize, T: Copy> $trait for Lanes<N, T> where Self: $of<Output = Self> {
            fn $method(&mut self, b: Self) { *self = *self $op b; }
        }
    };
}
assign!(AddAssign, add_assign, Add, +);
assign!(MulAssign, mul_assign, Mul, *);
assign!(BitXorAssign, bitxor_assign, BitXor, ^);

impl<const N: usize> BitAnd for Mask<N> {
    type Output = Self;
    fn bitand(self, b: Self) -> Self { Self(from_fn(|i| self.0[i] & b.0[i])) }
}

impl<const N: usize> Neg for Lanes<N> {
    type Output = Self;
    fn neg(self) -> Self { Self(self.0.map(|v| -v)) }
}

impl<const N: usize> Not for Mask<N> {
    type Output = Self;
    fn not(self) -> Self { Self(self.0.map(|v| !v)) }
}
