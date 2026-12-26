//! The float methods `core` lacks, under their `std` names. `core` omits float math that needs a
//! C math library, so on UEFI (`no_std`) call sites `use` this trait and keep writing
//! `x.sqrt()`. Hosted builds use `std`'s inherent methods and never compile this module.

pub(crate) trait FloatExt: Sized {
    fn sqrt(self) -> Self;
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
