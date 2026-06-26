# Design Spec — HA4 原生 vector retargeting baseline

- 日期: 2026-06-26
- 分支: `ha4-vector-baseline`(origin = `git@github.com:JUMP-HOWL/dex-retargeting.git`,upstream = `dexsuite/dex-retargeting`)
- 状态: 已批准,待转 writing-plans

---

## 1. 背景与目标

把 `dex-retargeting` 当 **baseline**,**忠实复现其原生 `VectorOptimizer`**,把 DexterHand 的人手 keypoints retarget 成 HA4 机器人手(`left_sharpa_wave_with_wrist`,22-DOF 左手)的手指 qpos。

- `dex-retargeting` 在整条 pipeline 中**只占 "retargeting" 一环**:输入 21 个手部 keypoints → 输出机器人手 qpos;不含物体、接触、物理、训练。
- 方向 = **A + vector**:把 HA4 注册为 vector 型机器人,用**原生**优化器(单一全局 scaling)跑出 baseline,再与已有的 d20 cache(`robot_hand_joint_targets`)做对照。
- **不**复刻 d20 的逐指自适应缩放(per-finger scaling)与 object/contact 增强 —— 那是 d20 相对 baseline 的增强,正是本工作要量化的 gap。
- baseline 只解**手指 22-DOF**;root 6DOF 直接用 cache `robot_hand_root_*`,物体用 cache `object_*`。

### 验收口径(用户选定)
"两者都要 + 显式 gap 分析":baseline 必须是**有效 retargeting**,且产出 **baseline-vs-d20 的量化对比报告**,但**不以数值对齐为通过条件**(单一 scaling 注定与逐指 scaling 有系统性差距)。详见 §6。

---

## 2. 关键事实(已核实)

### 数据(50 条 cache)
- 路径:本地 `/home/sharpa/dextercap/Assets/DexterHandObjects/replay_cache/d21_quality50_robot_root_palm_up45_v1/`;vePFS 同名副本 `/mnt/netdata/Team/Personal/gjh/dextercap/...`(已确认 50 条,dev 视角去 `netdata` 前缀)。
- 每条 `*_ha4_contact.npz`:700 帧 @ 20fps,object = 6cm `Cuboid`。
- 输入用 cache 自带的 `hand_keypoints (T,21,3)`(`keypoint_source = mano_21_keypoints`),**不需要** raw DexterHand / MANO。
- keypoint 约定(cache 元数据):`human_origin_idx = 0`;5 指尖 = `human_finger_idxs = [16,17,18,19,20]` → `[thumb, index, middle, ring, pinky]_fingertip`;帧对齐用 `mano_to_robot_local_rotation (3,3)`(把人手帧旋到机器人 base 帧)。
- d20 retarget 标识:`retarget_base_method = mano_keypoint_vector_ik_v1`,带 `finger_length_scale_factors = [1.33,1.21,1.16,1.21,1.35]`(逐指);`retarget_role = ...replay_not_physics_valid`。

### 资产(HA4)
- 共享 vePFS(只读):`/mnt/netdata/Team/Craftnet/RL/Assets/sharpa_ha4/HA4_URDF_XML/src/left_sharpa_wave/`(dev 视角 `/mnt/Team/Craftnet/...`)。
- `left_sharpa_wave_with_wrist`:`.urdf`(22 revolute)/`.usda`/`.xml`/meshes。URDF mesh 用 `package://left_sharpa_wave/...`;mesh 共 8.6MB,26 个被引用。
- pinocchio 加载 URDF model 实测 OK(nq=nv=22);retargeting 只需运动学,不读 mesh。

### 环境
- 复用 **dexmachina (vePFS) env**:`/mnt/netdata/Team/Personal/gjh/envs/dexmachina/bin/python`(py3.10, pinocchio 3.9, nlopt 2.9, torch 2.5, numpy 1.26)。
- 实测:能 import `dex_retargeting` 全栈 + `RetargetingConfig...build()` + 加载 HA4 URDF。
- **用法:跑脚本时 `sys.path.insert(0, <repo>/src)` 使用当前 0.5.0 源码,借用 env 的二进制依赖,不往共享 env 里 pip 装任何东西**(遵守"不污染共享资源"原则)。`yourdfpy` 是 repo 自带模块(`src/dex_retargeting/yourdfpy.py`),非外部依赖。
- Isaac Sim 可视化用 `IsaacLab-2.3.2`(dev 镜像自带 / 本地);与 retargeting env 分离。

### 关节顺序坑(已确认)
- pinocchio/dex_retargeting 的 dof 顺序 = **字母序**:index → middle → pinky → ring → thumb。
- cache `robot_hand_joint_names` = **解剖序**:thumb → index → middle → ring → pinky。
- 两者不同(仅 ring 段巧合对齐)。**全程按关节名映射,禁用裸 index**(对比 d20、驱动 Isaac Sim articulation 都适用)。

---

## 3. 仓库布局与改动(分支 `ha4-vector-baseline`)

```
robots/sharpa_ha4/                         # 新目录(不进 assets/ 子模块,assets/ 是 dex-urdf submodule)
  left_sharpa_wave_with_wrist.urdf         # 拷入;mesh 引用规整为仓库 loader 可解析
  meshes/*.STL                             # 拷入(8.6MB,26 个被引用)
src/dex_retargeting/constants.py           # 加 RobotName.sharpa_ha4 + ROBOT_NAME_MAP["sharpa_ha4"]
src/dex_retargeting/configs/teleop/sharpa_ha4_left.yml   # 新 vector 配置
example/vector_retargeting/
  retarget_from_cache.py                   # 驱动:cache → baseline qpos
  compare_to_d20.py                        # baseline vs d20 量化对比
  replay_isaacsim.py                       # Isaac Sim 回放(手 + 立方体)
tests/test_sharpa_ha4_config.py            # 配置可 build、dof=22
docs/superpowers/specs/2026-06-26-ha4-vector-baseline-design.md  # 本 spec
```
注册走库的标准工厂 `get_default_config_path(RobotName.sharpa_ha4, RetargetingType.vector, HandType.left)`,与内置手同一条路 = 最忠实。driver 用 `RetargetingConfig.set_default_urdf_dir(<repo>/robots)`,使 `urdf_path: sharpa_ha4/...` 解析正确。

---

## 4. 核心配置 `sharpa_ha4_left.yml`

```yaml
retargeting:
  type: vector
  urdf_path: sharpa_ha4/left_sharpa_wave_with_wrist.urdf
  target_origin_link_names: [left_hand_C_MC, left_hand_C_MC, left_hand_C_MC, left_hand_C_MC, left_hand_C_MC]
  target_task_link_names:   [left_thumb_fingertip, left_index_fingertip, left_middle_fingertip, left_ring_fingertip, left_pinky_fingertip]
  target_link_human_indices: [[0,0,0,0,0],[16,17,18,19,20]]   # origin=kp0;5指尖=kp16..20
  scaling_factor: 1.25          # 几何固定值(HA4/人手指长比均值);另测 1.2/1.3 敏感性
  low_pass_alpha: 1.0           # 离线轨迹已平滑,不额外滤波
```
- origin link 用 `left_hand_C_MC`(对应人手 kp0,与 d20 origin 一致 → 公平对照)。`left_hand_C_MC` 相对 base 是 fixed,origin 为常量。

---

## 5. 数据流(三段,环境分离)

```
cache npz ──[retarget_from_cache.py · 本地 · dexmachina env(源码 PYTHONPATH 注入)]──▶ baseline_qpos_<clip>.npz
  读: hand_keypoints(T,21,3), mano_to_robot_local_rotation(3,3)
  每帧: kp_robot = R·kp ; ref = kp_robot[16..20] − kp_robot[0] ; qpos = retargeting.retarget(ref)
  存: qpos(T,22, dex dof 序) + dof_joint_names + 元信息(config、scaling、clip)

baseline_qpos + cache ──[compare_to_d20.py · 本地]──▶ 对比报告(csv/md + png 曲线)

baseline_qpos + cache USD ──[replay_isaacsim.py · dev 调试 / 本地展示 · IsaacLab env]──▶ Isaac Sim 回放
  HA4 USD + Cuboid USD;每帧 root=robot_hand_root_*,关节=qpos(按名映射),物体=object_*
```
- `retarget_from_cache.py` 结构对标 `example/vector_retargeting/detect_from_video.py:45-57`,仅把 MediaPipe 出的 `joint_pos` 换成 cache `hand_keypoints`(经 R 旋转)。
- 三脚本职责单一、接口清晰(文件即数据契约:npz)。

---

## 6. 验收标准

### A. baseline 必须是有效 retargeting(硬性)
- 50 条全部跑完,无 NaN;qpos 全部落在 URDF 关节限位内;
- 每条 `SeqRetargeting` 收敛(残差日志正常);
- 帧对齐自检:FK 算出的 `(指尖 − origin)` 与 `1.25·(人手指尖 − kp0)` 的夹角中位数 < ~15°(松阈值);
- Isaac Sim 回放手 + 立方体无明显穿模 / 错位 / 抖动。

### B. gap 分析报告(交付物,非通过门槛)
- 逐关节 RMSE(度)、逐帧平均关节误差曲线;
- 指尖 3D 位置误差(mm,FK 算 baseline vs d20);
- 50 条聚合统计 + scaling ∈ {1.2, 1.25, 1.3} 敏感性;
- 文字说明 gap 主因 = 单一 vs 逐指 scaling。

---

## 7. 风险与测试

### 风险缓解
1. 关节顺序 → 按名映射(已确认必要)。
2. 帧对齐 → 用 cache 的 `mano_to_robot_local_rotation`,并用 §6-A 夹角指标自检。
3. mesh `package://` → 拷入 repo 后规整为可解析路径(相对 `meshes/...` 或 package 映射,mirror 内置手惯例)。
4. numpy 1.26 vs repo ≥2.0 → 已验证 build OK;留意 numpy2-only API。
5. Isaac Sim USD 路径在 dev 是 `/mnt/Team/...`(无 netdata)→ 脚本做前缀重映射。

### 测试
1. pytest 仿 `tests/test_retargeting_config.py`:断言 `sharpa_ha4_left` 能 build、dof=22。
2. smoke:单条跑通,断言 qpos 形状 (T,22) / 无 NaN / 在限位内。
3. 全量 50 条出对比报告。
4. Isaac Sim 回放 1–2 条截图核查。

---

## 8. 不在范围内(明确排除)

- raw DexterHand / MANO(`/home/sharpa/Downloads/mano_v1_2.zip`):v1 不用,留给 v2 自产数据。
- d20 的逐指 scaling / object / contact 增强:不复刻。
- 训练(IL/RL)、IsaacLab task、sim2real:后续阶段。
- per-finger scaling 对 `VectorOptimizer` 的代码扩展:留给 v2(若要在本仓库精确复现 d20)。

---

## 9. 运行/同步约定

- retargeting **本地**跑(CPU 轻量,迭代快);Isaac Sim 可视化调试在 **dev gjh-dev-sim-4090-2**(GPU + 截图 / 读变量 / 录屏),稳定后在**本地 Isaac Sim** 正式展示。
- git:本地 `push origin <branch>` → 开发机 `pull`(fork 公开,HTTPS 即可)。
