//! `simd_to_exp` must agree, lane by lane, with the scalar `to_exp`.

use simba::scalar::ComplexField;
use simba::simd::{SimdComplexField, SimdValue};

// Values below one, above one, and both signs.
const VALUES: [f32; 8] = [0.0, 0.25, 0.5, 1.0, 2.0, -0.25, -1.0, -2.0];

fn check<S>()
where
    S: SimdComplexField<Element = f32, SimdRealField = S> + SimdValue<Element = f32>,
{
    for x in VALUES {
        let (modulus, exp) = S::splat(x).simd_to_exp();
        for i in 0..S::LANES {
            assert_eq!(
                (modulus.extract(i), exp.extract(i)),
                x.to_exp(),
                "x = {x}, lane {i}"
            );
        }
    }
}

#[test]
fn auto_simd() {
    check::<simba::simd::AutoF32x4>();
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
