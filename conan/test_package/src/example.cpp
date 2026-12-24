#include <libresparse.h>

#include <cstdio>
#include <cstdlib>

int main() {
    uint32_t major = 0, minor = 0, patch = 0;
    ls_version(&major, &minor, &patch);
    std::printf("libresparse C/C++ ABI v%u.%u.%u\n", major, minor, patch);

    struct BackendInfo {
        ls_backend_t id;
        const char* name;
    };
    const BackendInfo backends[] = {
        {LS_BACKEND_CUDA, "cuda"},
        {LS_BACKEND_HIP, "hip"},
        {LS_BACKEND_METAL, "metal"},
        {LS_BACKEND_METAL_NATIVE, "metal-native"},
        {LS_BACKEND_WGPU_SPIRV, "wgpu-spirv"},
        {LS_BACKEND_WGPU, "wgpu"},
    };

    int compiled_count = 0;
    for (const auto& b : backends) {
        const int avail = ls_backend_is_available(b.id);
        std::printf("  backend %-12s : %s\n", b.name, avail ? "compiled" : "disabled");
        compiled_count += avail ? 1 : 0;
    }

    if (compiled_count == 0) {
        std::fprintf(stderr, "ERROR: expected at least one compiled GPU backend\n");
        return EXIT_FAILURE;
    }

    // Verify null-safe destructor linkage.
    ls_context_destroy(nullptr);
    return EXIT_SUCCESS;
}
