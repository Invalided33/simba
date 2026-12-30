//! The cardinal functions are one at zero, which must be decided lane by lane.

use approx::assert_relative_eq;
use num_complex::Complex;
use simba::scalar::ComplexField;
use simba::simd::{AutoF32x4, SimdComplexField, SimdValue};

// A vector with both zero and nonzero lanes.
fn mixed<S: SimdValue<Element = f32>>() -> S {
    let mut x = S::splat(0.0);
    x.replace(1, 0.5);
    x.replace(3, -2.0);
    x
}

fn check<S: SimdComplexField + SimdValue<Element = f32>>() {
    let x = mixed::<S>();
    for i in 0..S::LANES {
        let lane = x.extract(i);
        let sinc = x.clone().simd_sinc().extract(i);
        let sinhc = x.clone().simd_sinhc().extract(i);
        let cosc = x.clone().simd_cosc().extract(i);
        let coshc = x.clone().simd_coshc().extract(i);
        assert_relative_eq!(sinc, lane.sinc(), epsilon = 1.0e-5);
        assert_relative_eq!(sinhc, lane.sinhc(), epsilon = 1.0e-5);
        assert_relative_eq!(cosc, lane.cosc(), epsilon = 1.0e-5);
        assert_relative_eq!(coshc, lane.coshc(), epsilon = 1.0e-5);
    }
}

#[test]
fn auto_simd() {
    check::<AutoF32x4>();
}

#[cfg(feature = "wide")]
#[test]
fn wide() {
    check::<simba::simd::WideF32x4>();
    check::<simba::simd::WideF32x8>();
}

#[cfg(feature = "portable_simd")]
#[test]
fn portable_simd() {
    check::<simba::simd::f32x4>();
}

#[test]
fn complex() {
    let x = Complex::new(mixed::<AutoF32x4>(), AutoF32x4::splat(0.0));
    let sinc = x.simd_sinc();
    for i in 0..AutoF32x4::LANES {
        let expected = Complex::new(x.re.extract(i), 0.0).sinc();
        assert_relative_eq!(sinc.re.extract(i), expected.re, epsilon = 1.0e-5);
        assert_relative_eq!(sinc.im.extract(i), expected.im, epsilon = 1.0e-5);
    }
}
