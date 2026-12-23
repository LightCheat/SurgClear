"""Phase 12.1–12.3 only: no epoch or adapter export entry points."""

from importlib import import_module

COMMANDS = {
    "sft-download": ("download.main", "下载并校验本地原始 Qwen3-VL 权重"),
    "sft-audit": ("audit.audit", "复核配对开发场景与失败类型"),
    "sft-build": ("dataset_builder.main", "重放失败分支并构建按场景划分的决策数据"),
    "sft-validate": ("data_validator.validate", "逐条校验原始证据、图像、模板及标签边界"),
    "sft-probe": ("probe.main", "只做一个临时 QLoRA 批次的显存和梯度检查，不保存适配器"),
}


def add_commands(subs):
    for name, (_, description) in COMMANDS.items():
        subs.add_parser(name, help=description, description=description)


def run(mode):
    module, fn = COMMANDS[mode][0].split(".")
    getattr(import_module("." + module, __package__), fn)()
