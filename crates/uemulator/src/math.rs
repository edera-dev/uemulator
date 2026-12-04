//! The float methods `core` lacks, under their `std` names. `core` omits float math that needs a
//! C math library, so on UEFI (`no_std`) call sites `use` these traits and keep writing
//! `x.sqrt()`. Hosted builds use `std`'s inherent methods and never compile this module.

pub(crate) trait FloatExt: Sized {
    fn sqrt(self) -> Self;
}

/// `f64`-only methods, used by the x87 transcendental instructions.
pub(crate) trait Float64Ext {
    fn powi(self, n: i32) -> f64;
    fn exp_m1(self) -> f64;
    fn log2(self) -> f64;
    fn tan(self) -> f64;
    fn sin(self) -> f64;
    fn cos(self) -> f64;
    fn atan2(self, x: f64) -> f64;
}

impl FloatExt for f64 {
    fn sqrt(self) -> f64 {
        libm::sqrt(self)
    }
}

impl FloatExt for f32 {
    fn sqrt(self) -> f32 {
        libm::sqrtf(self)
    }
}

impl Float64Ext for f64 {
    fn powi(self, n: i32) -> f64 {
        libm::pow(self, n as f64)
    }
    fn exp_m1(self) -> f64 {
        libm::expm1(self)
    }
    fn log2(self) -> f64 {
        libm::log2(self)
    }
    fn tan(self) -> f64 {
        libm::tan(self)
    }
    fn sin(self) -> f64 {
        libm::sin(self)
    }
    fn cos(self) -> f64 {
        libm::cos(self)
    }
    fn atan2(self, x: f64) -> f64 {
        libm::atan2(self, x)
    }
}
