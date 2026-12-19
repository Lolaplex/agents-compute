from agents_compute.hardware import probe_hardware, recommend

GB = 1024 ** 3


def probe(**overrides):
    kwargs = dict(
        nvidia_smi_fn=lambda: None,
        ram_bytes_fn=lambda: 16 * GB,
    )
    kwargs.update(overrides)
    return probe_hardware(**kwargs)


class TestProbe:
    def test_cpu_and_ram_detected(self):
        profile = probe()
        assert profile.cpu_cores >= 1
        assert profile.ram_gb == 16.0
        assert profile.os_name in {"windows", "linux", "darwin"}

    def test_nvidia_gpu_vram(self):
        profile = probe(nvidia_smi_fn=lambda: {"name": "RTX 4090", "vram_mb": 24576.0})
        assert profile.gpu_name == "RTX 4090"
        assert profile.vram_gb == 24.0
        assert not profile.unified_memory

    def test_no_gpu_zero_vram(self):
        profile = probe()
        assert profile.vram_gb == 0.0

    def test_injectable_ram(self):
        profile = probe(ram_bytes_fn=lambda: 8 * GB)
        assert profile.ram_gb == 8.0

    def test_serializes(self):
        data = probe().to_dict()
        for key in ("cpu_cores", "ram_gb", "gpu_name", "vram_gb", "unified_memory",
                    "os_name", "recommended_tier", "recommended_packs"):
            assert key in data


class TestRecommendations:
    def test_pro_32b_for_24gb_vram(self):
        tier, packs = recommend(ram_gb=32, vram_gb=24, unified_memory=False, os_name="windows")
        assert tier == "pro"
        assert "pro-32b" in packs

    def test_mid_8b_for_8gb_vram(self):
        tier, packs = recommend(ram_gb=16, vram_gb=8, unified_memory=False, os_name="windows")
        assert tier == "mid"
        assert "mid-8b" in packs

    def test_mid_for_16gb_unified_apple(self):
        tier, packs = recommend(ram_gb=16, vram_gb=0, unified_memory=True, os_name="darwin")
        assert tier == "mid"
        assert "mid-8b" in packs

    def test_starter_600m_for_constrained_hardware(self):
        tier, packs = recommend(ram_gb=8, vram_gb=2, unified_memory=False, os_name="linux")
        assert "starter-600m" in packs
        assert tier == "starter"

    def test_starter_pack_always_present_below_mid(self):
        for ram in (4, 8):
            _, packs = recommend(ram_gb=ram, vram_gb=0, unified_memory=False, os_name="linux")
            assert "starter-600m" in packs

    def test_32gb_vram_pro(self):
        profile = probe(nvidia_smi_fn=lambda: {"name": "RTX 5090", "vram_mb": 32768.0})
        assert profile.recommended_tier == "pro"
        assert profile.recommended_packs == ["pro-32b"]
