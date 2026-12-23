# PiPER 模型来源

双臂仿真使用 [MuJoCo Menagerie 的 AgileX PiPER](https://github.com/google-deepmind/mujoco_menagerie/tree/fb36886b3023db08c198264e1e9956ab202c3e3b/agilex_piper)，由 Omar Rayyan 贡献，源自 [AgileX Robotics 的公开描述](https://github.com/agilexrobotics/piper_ros)。模型按随附的 [MIT 许可](../assets/piper-LICENSE) 使用。

- [piper.xml](../assets/piper.xml) 保留上游单臂 MJCF。
- [piper-meshes.zip](../assets/piper-meshes.zip) 含该 MJCF 实际引用的 82 个原始 OBJ 和 STL 文件。按原路径存放并与上游 Git 文件哈希逐一核对，加载时直接读入 MuJoCo 虚拟文件系统。
- [装配脚本](__init__.py) 将两份单臂挂在独立立柱上，分别添加 `left_` 和 `right_` 前缀，合并为一个双臂初始姿态。碰撞代理保留但不渲染。可选的器械及其安装位姿为 Surgical-RUA 的仿真假设。

[启动方式及坐标约定](../README.md#松灵-piper-双臂)
