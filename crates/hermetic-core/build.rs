// SPDX-License-Identifier: AGPL-3.0-or-later
//! The repository this was built in.
//!
//! It is a last resort - the engine is normally found next to the running
//! binary - but it has to be compiled in, and a compiled-in path is the path
//! of the machine that did the compiling. A release build remaps it, so the
//! binary that is sold does not carry one machine's home directory in it.
//!
//! Set HERMETIC_BUILD_MANIFEST_DIR to override it.

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let remapped = std::env::var("HERMETIC_BUILD_MANIFEST_DIR")
        .unwrap_or(manifest);
    println!("cargo:rustc-env=HERMETIC_BUILD_MANIFEST_DIR={remapped}");
    println!("cargo:rerun-if-env-changed=HERMETIC_BUILD_MANIFEST_DIR");
    println!("cargo:rerun-if-changed=build.rs");
}
