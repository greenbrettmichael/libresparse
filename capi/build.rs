fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // Transitive `buildid` crate (via `cubecl-runtime`) references Mach-O
        // `__mh_execute_header`, which is defined by the host executable at load
        // time rather than inside a macOS `cdylib`.
        println!("cargo::rustc-cdylib-link-arg=-Wl,-undefined,dynamic_lookup");
    }
}
