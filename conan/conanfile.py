import os
import shutil

from conan import ConanFile
from conan.errors import ConanInvalidConfiguration
from conan.tools.files import copy


class LibreSparseConan(ConanFile):
    name = "libresparse"
    version = "0.1.0"
    package_type = "library"

    license = "MIT OR Apache-2.0"
    url = "https://github.com/greenbrettmichael/libresparse"
    homepage = "https://greenbrettmichael.github.io/libresparse/"
    description = (
        "Portable GPU sparse and dense linear solver library (C99/C++ ABI) "
        "supporting CUDA, AMD HIP/ROCm, Apple Metal, Vulkan SPIR-V, and WebGPU"
    )
    topics = (
        "sparse",
        "linear-algebra",
        "solver",
        "gpu",
        "cuda",
        "hip",
        "rocm",
        "metal",
        "vulkan",
        "spirv",
        "webgpu",
    )

    settings = "os", "compiler", "build_type", "arch"
    options = {
        "shared": [True, False],
        "fPIC": [True, False],
        "cuda": [True, False],
        "hip": [True, False],
        "metal": [True, False],
        "metal_native": [True, False],
        "spirv": [True, False],
        "webgpu": [True, False],
    }
    default_options = {
        "shared": True,
        "fPIC": True,
        "cuda": False,
        "hip": False,
        "metal": False,
        "metal_native": False,
        "spirv": True,
        "webgpu": False,
    }

    def config_options(self):
        if self.settings.os == "Windows":
            self.options.rm_safe("fPIC")
        if self.settings.os == "Macos":
            # Default to Metal (wgpu-msl) on macOS instead of Vulkan SPIR-V.
            self.options.metal = True
            self.options.spirv = False

    def configure(self):
        if self.options.shared:
            self.options.rm_safe("fPIC")
        # Pure C99 ABI: binary is independent of C++ standard and stdlib.
        self.settings.rm_safe("compiler.cppstd")
        self.settings.rm_safe("compiler.libcxx")

    def _selected_features(self):
        features = []
        if self.options.cuda:
            features.append("cuda")
        if self.options.hip:
            features.append("hip")
        if self.options.metal:
            features.append("metal")
        if self.options.metal_native:
            features.append("metal-native")
        if self.options.spirv:
            features.append("spirv")
        if self.options.webgpu:
            features.append("webgpu")
        return features

    def validate(self):
        if not self._selected_features():
            raise ConanInvalidConfiguration(
                "At least one GPU backend option must be enabled "
                "(cuda, hip, metal, metal_native, spirv, or webgpu)."
            )
        if self.settings.os == "Macos":
            if self.options.cuda:
                raise ConanInvalidConfiguration("CUDA is not supported on macOS.")
            if self.options.hip:
                raise ConanInvalidConfiguration("AMD HIP/ROCm is not supported on macOS.")
        else:
            if self.options.metal_native:
                raise ConanInvalidConfiguration(
                    "Native Apple Metal (metal_native) is only supported on macOS."
                )

    def export_sources(self):
        repo_root = os.path.abspath(os.path.join(self.recipe_folder, ".."))
        for fname in ("Cargo.toml", "Cargo.lock", "README.md", "LICENSE-MIT", "LICENSE-APACHE"):
            src = os.path.join(repo_root, fname)
            if os.path.exists(src):
                copy(self, fname, src=repo_root, dst=self.export_sources_folder)
        copy(self, "*.rs", src=os.path.join(repo_root, "src"), dst=os.path.join(self.export_sources_folder, "src"))
        copy(
            self,
            "*.rs",
            src=os.path.join(repo_root, "benches"),
            dst=os.path.join(self.export_sources_folder, "benches"),
        )
        copy(
            self,
            "Cargo.toml",
            src=os.path.join(repo_root, "capi"),
            dst=os.path.join(self.export_sources_folder, "capi"),
        )
        copy(
            self,
            "*.rs",
            src=os.path.join(repo_root, "capi", "src"),
            dst=os.path.join(self.export_sources_folder, "capi", "src"),
        )
        copy(
            self,
            "*.h",
            src=os.path.join(repo_root, "capi", "include"),
            dst=os.path.join(self.export_sources_folder, "capi", "include"),
        )

    def _cargo_profile_dir(self):
        return "debug" if self.settings.build_type == "Debug" else "release"

    def build(self):
        features = ",".join(self._selected_features())
        target_dir = os.path.join(self.build_folder, "cargo-target")
        cmd = [
            "cargo",
            "build",
            "-p",
            "libresparse-capi",
            "--no-default-features",
            "--features",
            features,
            "--target-dir",
            f'"{target_dir}"',
        ]
        if self.settings.build_type != "Debug":
            cmd.append("--release")

        env_prefix = ""
        if not self.options.shared and self.options.get_safe("fPIC", False) and self.settings.os != "Windows":
            existing = os.environ.get("RUSTFLAGS", "")
            reloc = "-C relocation-model=pic"
            rustflags = f"{existing} {reloc}".strip()
            env_prefix = f'RUSTFLAGS="{rustflags}" '

        self.run(f"{env_prefix}{' '.join(cmd)}", cwd=self.source_folder)

    def package(self):
        copy(self, "LICENSE-MIT", src=self.source_folder, dst=os.path.join(self.package_folder, "licenses"))
        copy(self, "LICENSE-APACHE", src=self.source_folder, dst=os.path.join(self.package_folder, "licenses"))
        copy(
            self,
            "libresparse.h",
            src=os.path.join(self.source_folder, "capi", "include"),
            dst=os.path.join(self.package_folder, "include"),
        )

        out_dir = os.path.join(self.build_folder, "cargo-target", self._cargo_profile_dir())
        lib_dir = os.path.join(self.package_folder, "lib")
        bin_dir = os.path.join(self.package_folder, "bin")
        os.makedirs(lib_dir, exist_ok=True)

        if self.options.shared:
            if self.settings.os == "Windows":
                os.makedirs(bin_dir, exist_ok=True)
                copy(self, "libresparse.dll", src=out_dir, dst=bin_dir)
                implib = os.path.join(out_dir, "libresparse.dll.lib")
                if os.path.exists(implib):
                    shutil.copy2(implib, os.path.join(lib_dir, "libresparse.lib"))
            elif self.settings.os == "Macos":
                copy(self, "liblibresparse.dylib", src=out_dir, dst=lib_dir)
            else:
                copy(self, "liblibresparse.so", src=out_dir, dst=lib_dir)
        else:
            if self.settings.os == "Windows":
                copy(self, "libresparse.lib", src=out_dir, dst=lib_dir)
            else:
                copy(self, "liblibresparse.a", src=out_dir, dst=lib_dir)

    def package_info(self):
        self.cpp_info.set_property("cmake_file_name", "libresparse")
        self.cpp_info.set_property("cmake_target_name", "libresparse::libresparse")
        self.cpp_info.set_property("pkg_config_name", "libresparse")

        self.cpp_info.libs = ["libresparse"]

        if not self.options.shared:
            self.cpp_info.defines = ["LIBRESPARSE_STATIC"]
            if self.settings.os in ("Linux", "FreeBSD"):
                self.cpp_info.system_libs = ["pthread", "dl", "m"]
            elif self.settings.os == "Macos":
                self.cpp_info.frameworks = [
                    "Security",
                    "CoreFoundation",
                    "Metal",
                    "QuartzCore",
                ]
                self.cpp_info.system_libs = ["pthread", "m"]
            elif self.settings.os == "Windows":
                self.cpp_info.system_libs = ["ws2_32", "bcrypt", "userenv", "ntdll"]
