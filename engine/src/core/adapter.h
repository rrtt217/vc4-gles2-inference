#pragma once

#include <cstdint>
#include <string>
#include <vector>

class Model;

// MMAD v1 adapter container (docs/adapter-format.md).  Adapter::load parses
// one self-contained file and validates its header, metadata, CRC32s, content
// FNV-64 and geometry; the target Model is checked separately with matches().
struct AdapterGeometry {
    uint8_t target_arch = 0;
    int32_t dim = 0, hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_size = 0;
};

struct AdapterTensor {
    uint16_t kind = 0;
    uint8_t dtype = 0;      // 0=f32, 1=f16, 2=q8
    uint32_t rows = 0, cols = 0;
    float scale = 1.0f;
    std::vector<float> data; // decoded, row-major
};

struct AdapterModule {
    uint16_t layer = 0;
    uint8_t target_id = 0;
    uint8_t rank = 0;
    float scale = 1.0f;
    uint32_t a_index = 0, b_index = 0; // indices into tensors()
};

class Adapter {
public:
    static constexpr uint8_t kTypeRwkvState = 1;
    static constexpr uint8_t kTypeLora = 2;
    static constexpr uint8_t kArchDenseHybrid = 1;
    static constexpr uint8_t kArchMoe = 2;
    static constexpr uint8_t kArchRwkv7 = 3;
    static constexpr uint8_t kArchEncdec = 4;

    static bool load(const std::string& path, Adapter& out, std::string* err = nullptr);
    static AdapterGeometry geometry_for_model(const Model& m);

    bool matches(const AdapterGeometry& g, std::string* err = nullptr) const;
    bool matches(const Model& m, std::string* err = nullptr) const;

    uint16_t version() const { return version_; }
    uint16_t type() const { return type_; }
    uint32_t flags() const { return flags_; }
    uint64_t content_fnv64() const { return content_fnv64_; }
    const AdapterGeometry& geometry() const { return geometry_; }
    const std::string& name() const { return name_; }
    const std::string& base_model() const { return base_model_; }
    const std::vector<AdapterTensor>& tensors() const { return tensors_; }

    bool is_rwkv_state() const { return type_ == kTypeRwkvState; }
    bool is_lora() const { return type_ == kTypeLora; }

    // RWKV state (adapter_type 1)
    uint8_t state_dtype() const { return state_dtype_; }
    uint8_t state_flags() const { return state_flags_; }
    bool has_shift() const { return (state_flags_ & 2) != 0; }

    // LoRA (adapter_type 2)
    uint16_t default_r() const { return default_r_; }
    uint8_t lora_dtype() const { return lora_dtype_; }
    bool rslora() const { return (lora_flags_ & 1) != 0; }
    float default_alpha() const { return default_alpha_; }
    const std::vector<AdapterModule>& modules() const { return modules_; }

private:
    uint16_t version_ = 0, type_ = 0;
    uint32_t flags_ = 0;
    uint64_t content_fnv64_ = 0;
    AdapterGeometry geometry_;
    std::string name_, base_model_;
    std::vector<AdapterTensor> tensors_;
    uint8_t state_dtype_ = 0, state_flags_ = 0;
    uint16_t default_r_ = 0;
    uint8_t lora_dtype_ = 0, lora_flags_ = 0;
    float default_alpha_ = 0.0f;
    std::vector<AdapterModule> modules_;
};
