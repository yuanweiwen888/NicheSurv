# TRIAGE-MIL 论文阅读卡

> Source coverage: 完整论文 PDF（11页；未提供补充材料）  
> Extraction confidence: Mixed（PDF文字层可提取；主要图表已渲染核对；阅读卡脚本因缺少 PyMuPDF 未通过）  
> Locator mode: structure-grounded（只引用章节、公式、图表，不使用PDF页码）  
> Primary analytical lens: methods  
> Secondary analytical lens: clinical（患者级生存终点与队列评估）  
> Context verification: paper-only  
> Card completeness: Complete relative to supplied source  
> Source: 用户提供的 MICCAI accepted-version PDF；原始 PDF 未随仓库上传。

**定位说明：** bundled `prepare_paper.py` 在当前运行环境因缺少 PyMuPDF 退出；随后使用系统 Poppler 提取了全文并渲染 PDF，检查了方法图、结果表、可解释性图和结论。为遵守页码定位规则，正文引用只使用结构编号。未检索外部文献，也未核验代码仓库。

## 术语表

| 规范写法 | 首次定义 | 本卡中的用法 |
|---|---|---|
| TRIAGE-MIL | Multi-Axis Instance Selection and Semantic Hypergraph Modeling for Survival Prediction from Whole-Slide Images | 论文方法名 |
| MASS | Multi-Axis Stratified Sampling，多轴分层采样 | 对 tile 做质量过滤并按四类代理指标选样 |
| WSI | whole-slide image，全视野数字病理切片 | 患者级输入图像 |
| MIL | multiple instance learning，多实例学习 | 把一张WSI表示为一袋tile并预测患者结局 |
| MH / TR / MI / TD | morphologic heterogeneity / tissue regularity / microenvironmental interface / tissue diversity | MASS的四个“轴”标签；不是病理医生标注的组织类别 |
| C-index | concordance index，一致性指数 | 生存风险排序指标 |
| KM | Kaplan–Meier | 风险分组生存曲线分析 |

**术语边界：** Table 1 的 `In-House (790 cases)` 是 Stanford 内部 CRC 队列；`CRC (565 cases)` 是 TCGA COAD-READ 队列。以下分别称“内部CRC”和“TCGA COAD-READ”，避免同名混淆。[Paper: Section 3, Table 1]

## 01 基本信息

- **题目：** *TRIAGE-MIL: Multi-Axis Instance Selection and Semantic Hypergraph Modeling for Survival Prediction from Whole-Slide Images*。
- **作者：** Barathi Subramanian、Rathinaraja Jeyaraj、Songmi Noh、George A. Fisher、Jeanne Shen。PDF列出的机构为 Stanford University 和 CHA University College of Medicine；通讯作者为 Jeanne Shen。[Paper: title block]
- **会议与年份：** PDF首页有 MICCAI accepted-version 标识；文件名标注2026 MICCAI。附件中未见最终 Springer 书目信息或 DOI，本卡不补猜出版信息。[Paper: title block]
- **论文类型：** 方法论文，包含患者级生存预测评估。
- **关键词：** Hypergraph Modeling、MIL、Survival Prediction。[Paper: Abstract]
- **代码：** 论文首页给出 `https://github.com/barathi-1993/TRIAGE-MIL`。本次未检查代码实现与论文文字是否完全一致。[Paper: Abstract]
- **研究位置：** `[Analysis]` 与你此前分享的 C+V+S 局部 Niche 工作相关，但任务单位不同：本文选的是整张WSI里的 tile，目标是患者生存风险；你的工作先在物理半径下构建细胞邻域，目标更偏向 Niche 发现与解释。

## 02 一句话概括

`[Paper]` TRIAGE-MIL先用MASS从每张WSI中筛出固定预算、覆盖四类形态代理的4096个tile，再用带语义分组和超边的层次超图MIL进行患者级风险预测；在六个队列的队列内五折测试中，平均C-index为0.685±0.025，优于表中最佳基线OTSurv的0.652±0.028。[Paper: Abstract; Section 3.1, Table 1]

## 03 研究问题

- **具体问题：** WSI包含数万tile，风险信号可能稀疏、局部且跨组织区室协同；如何在有限计算预算下保留这类tile，并显式建模多块组织间的高阶关系？[Paper: Introduction]
- **作者认为既有方法的不足：** 随机/均匀抽样可能漏掉稀有的预后区域；普通MIL把tile当无序集合；图MIL主要用成对边，不能显式表示多个区域共同构成的组织关系。[Paper: Introduction]
- **研究问题：** 能否通过“无监督代理分层选样 + 语义层次超图关系建模”，在固定tile预算下改善多队列生存风险排序？[Paper: Sections 1–2]
- **范围边界：** 论文测的是生存排序与风险分组，不是治疗因果效应、临床效用或生物机制的直接验证。[Analysis: Sections 3.1, 3.3]

## 04 研究背景与发展路径

`[Paper-framed; external verification not performed]` 论文给出的发展逻辑是：

1. **普通MIL：** 将WSI编码成tile特征集合，再做均值、最大值或注意力聚合；计算可控，但容易忽视空间结构。
2. **图MIL：** 用tile作为节点、空间邻近作为边，恢复局部拓扑；论文认为成对边对跨区室高阶组合的表达仍不直接。
3. **本文路线：** 先从固定预算内提高tile覆盖质量，再用由语义分组诱导的超边表示多个tile/超节点间的集合关系。[Paper: Introduction; Figure 1]

我没有把这段写成独立核验过的领域史；这是论文自身对相关工作的概括。

## 05 论文指出的核心痛点

| 痛点 | 论文中的表现 | 作者给出的解释 | 对应证据 |
|---|---|---|---|
| 预后信号稀疏且长尾 | 少量tile可能决定风险，随机抽样可能没抽到 | 风险相关形态并非均匀分布 | Introduction；Figure 1–2 |
| 无序聚合丢组织上下文 | mean/max/attention MIL把tile作为集合 | 浸润前沿、腺体结构、间质边界及免疫浸润依赖组织关系 | Introduction |
| 成对边不表达集合关系 | graph MIL以pairwise edges为主 | 多个区室协同行动的模式不一定适合用单条边表达 | Introduction；Section 2.2 |
| 低质量与站点特征干扰 | 组织mask后仍可能留有低质量embedding | 低质量tile可能污染风险估计 | Introduction；Section 2.1 |

这些“原因”是作者的研究动机；论文实验检验了相应模块的整体贡献，但没有逐一验证病理机制。[Analysis: Table 2]

## 06 核心想法

1. **表面方法 `[Paper]`：** 先做质量过滤及四轴分层，后做语义层次超图MIL；预算固定为每张WSI 4096个tile。[Paper: Sections 2.1–2.2; Section 3]
2. **核心洞见 `[Analysis]`：** 选什么实例和实例之间怎样联系，是两个不同的问题；若先漏掉稀有组织区域，后续再复杂的图模型也无法恢复它们。MASS给出“哪些tile进入模型”的选择先验，超图再决定“这些tile如何成组互动”。[Paper: Figure 1; Table 2]
3. **可以迁移的原则 `[Analysis]`：** 在固定算力下，把采样覆盖、关系结构和下游目标分开设计、分开消融；不要把“选到特殊tile”本身等同于“发现了生物学机制”。[Paper: Sections 2–3]

## 07 方法总览

**数据流：**

`WSI → CLAM组织mask → 20×、256×256不重叠tile → UNI 1024维embedding → MASS质量过滤 → 四轴分层取K=4096 → 按语义标签聚类成super-node → 构造containment / intra-semantic / inter-semantic超边 → 超图消息传递 → gated attention pooling → 患者风险分数`

- **输入：** 一位患者的一张代表性肿瘤WSI；训练监督含随访时间和事件/删失状态。[Paper: Section 2; Section 3]
- **输出：** 患者级risk score；用于测试C-index和KM风险组分离。[Paper: Sections 2, 3.1]
- **模型训练：** AdamW，学习率2×10⁻⁴，batch size 4，梯度累计8，最多200 epoch，依据验证表现early stopping。[Paper: Section 3]
- **选择阶段无生存标签：** MASS的四轴分数及Optuna轴比例以embedding统计代理目标计算；最终生存预测器仍需患者结局训练，因此整体方法不是完全无监督。[Paper: Section 2.1; Section 3]
- **关键假设：** 四个embedding/坐标代理能提供互补覆盖；轴标签可用于构造有效的语义超边；固定4096预算和固定超图拓扑能适用于六个队列。[Paper: Sections 2–3]

## 08 核心模块拆解

| 模块 | 功能 | 为什么需要 | 输入与输出 | 支持证据 | 去除后的结果 / 未知 |
|---|---|---|---|---|---|
| 质量过滤 | 用embedding模长、异常程度、熵及综合分数筛tile；保留Q≥0.30 | 降低mask后残留的低质量实例 | 全部tile embedding → Xclean | 去除该模块后mean C-index 0.685→0.676 | 已有整体消融；Q的确切组合函数未在正文给出。[Paper: Section 2.1; Table 2] |
| MASS四轴 | MH方差、TR模长/方差、MI邻域MH变化、TD最远点采样 | 固定预算下覆盖多个embedding/空间变化模式 | Xclean及坐标 → 4096 tile和0–3轴标签 | 去除MASS、改单一MH Top-K后0.685→0.665 | 四个轴分别的独立消融、轴比例数值、排序敏感性未报告。[Paper: Section 2.1; Table 2] |
| 语义super-node | 每个MASS标签内用K-means聚成super-node，每个约12个tile | 把选中tile组织成更粗粒度的关系单元 | tile embedding和轴标签 → 均值embedding super-node | 去掉层次super-node后0.685→0.671 | 与超边类型的交互未分别隔离。[Paper: Section 2.2; Table 2] |
| 三类超边 | containment；同轴邻近；跨轴邻近 | 显式表示单个组、同类组内关系和跨区室关系 | incidence matrix H | 去掉关系建模后下降最大，0.685→0.660 | intra与inter边各自贡献、允许的跨轴组合未分别消融。[Paper: Section 2.2; Table 2] |
| 超图传播与风险头 | degree-normalized message passing，随后gated attention pooling和风险投影头 | 汇集高阶关系并得到patient-level风险 | tile embedding、H → 风险分数 | 完整模型优于多种基线；w/o relational ablation下降 | gated attention或风险头没有单独消融；正文未给出完整生存loss公式。[Paper: Figure 1; Section 2.2; Table 2] |

**MASS质量筛选细节：** 正文写到按slide自适应P2/P98筛模长、熵低于P3的tile移除，并要求综合分数Q≥0.30；但未给出Q如何组合三项分数的明确公式。[Paper: Section 2.1]

## 09 必要公式与符号

| 公式/规则 | 符号与作用 | 直觉 | 来源 |
|---|---|---|---|
| `r_i = f(X_i*)`, `|X_i*|=K≪N_i` | 第i位患者的完整tile集合X_i经MASS得到固定预算子集X_i*，预测风险r_i | 先把超大bag压成固定规模 | Section 2 |
| `s_j^MH = Var(x_j)` | MH用embedding维度变化表示形态异质代理 | 特征变化大的tile优先进入MH组 | Section 2.1 |
| `s_j^TR = ||x_j||₂ / (Var(x_j)+ε)` | TR代理“高模长、低方差”的规则/结构化表示 | embedding强度相对稳定变化大时，TR分数较高 | Section 2.1 |
| `s_j^MI = Std({s_k^MH : c_k∈N_τ(c_j)})` | MI对tile j的τ个空间近邻计算MH分数标准差 | 空间邻域里的异质性变化大，视作interface代理 | Section 2.1 |
| `Σ_a K_a=K`; `f_TD=1−(f_MH+f_TR+f_MI)`, `f_TD≥0.05` | 四轴的选择预算合计为K；TD比例为剩余量且有下限 | 避免某个代理占满全部预算，并确保TD保留一定配额 | Section 2.1 |
| `X^(m)=X^(m−1)+D_v⁻¹ H D_e⁻¹ Hᵀ X^(m−1) Θ^(m)` | H为tile–超边incidence matrix；D_v、D_e为节点与超边度矩阵；Θ为层权重 | 让tile沿共享超边传播信息，形成高阶关系聚合 | Section 2.2 |

**正文中的缺口：** 文中没有给出Q(x_j)由模长、异常程度、熵组成的精确公式；也没有在主文里写出生存训练loss的数学形式。因此我不补写常见Cox损失来替作者填空。[Paper: Sections 2.1–2.2]

## 10 实验设计与证据链

### 数据和评估设置

| 队列 | 患者数 | 事件数 | 删失比例 |
|---|---:|---:|---:|
| Stanford内部CRC | 790 | 228 | 71.1% |
| TCGA COAD-READ（Table 1列为CRC） | 565 | 120 | 78.8% |
| TCGA-LUAD | 382 | 128 | 66.5% |
| TCGA-STAD | 365 | 145 | 60.3% |
| TCGA-BLCA | 385 | 175 | 54.5% |
| TCGA-BRCA | 1008 | 141 | 86.0% |

每折按患者划分，按事件状态与生存时间四分位分层；60%训练、20%验证、20%独立测试；5折；所有基线都用同一训练/验证/测试协议。C-index只在该折held-out test上算，报告cohort内5折mean±s.d.。训练处理为20×，256×256 patches，UNI 1024维embedding，TRIAGE-MIL每张WSI固定K=4096；固定超图拓扑为kintra=10、kinter=5、每super-node 12 tile。[Paper: Section 3]

### 论文主证据与能支持的结论

| 实验 | 检验的主张 | 对照与条件 | 结果 | 支持到什么程度 | 不能据此说什么 | 来源 |
|---|---|---|---|---|---|---|
| 多队列模型比较 | 完整方法改善生存排序 | 六个队列内做相同5-fold患者级CV，13个baseline；每张WSI固定4096预算 | TRIAGE-MIL mean C-index 0.685±0.025；最佳基线OTSurv 0.652±0.028 | 在这六个队列各自的队列内测试划分上，预测排序平均更好 | 不等于训练一个癌种后可迁移到全新医院/癌种；没有报告模型间C-index差异检验 | Table 1; Section 3.1 |
| MASS及过滤消融 | 选样和质量控制有贡献 | 在完整模型上逐项移除组件 | w/o quality 0.676；w/o MASS/Naive Top-K 0.665；w/o semantic labels 0.672 | 这些设计在本文pipeline中分别与更高mean C-index相关 | 不证明四个轴都必要，也没有说明某个轴单独的因果贡献 | Table 2; Section 3.2 |
| 关系/层次消融 | 超图关系和super-node有贡献 | 去掉关系传播，或去掉层次super-node | w/o relational 0.660；w/o super-node 0.671 | 关系建模一项的消融降幅最大；与其有用的解释一致 | 不证明“高阶超图”必然优于所有可比pairwise图，文中未给此处专门控制实验 | Table 2 |
| 风险分组KM | 模型风险排序可分出生存组 | 每折用训练集risk中位数定阈值，映射到held-out患者，再将out-of-fold结果合并 | 六个队列log-rank p<0.05 | 该分组规则在这些样本中出现KM曲线分离 | p<0.05不是临床效用或治疗效应，也不是校准证据 | Section 3.1; Figure 3 |
| 定性解释图 | 可视化高/低风险代表病例的tile关注 | 两个示例切片；关注只画在MASS选中的K=4096 tile上 | 高风险例关注较集中于肿瘤相关和interface区域；低风险例更分散 | 给出可视化假说和例子 | 不能证明这些tile就是生物机制、也不是密集像素分割或病理专家验证 | Section 3.3; Figure 3 |

## 11 结论的正确边界

- **任务：** 风险排序（C-index）及训练集阈值下的风险组KM分离；论文没有报告校准指标，结论末尾也把改善calibration列为未来方向。[Paper: Section 3.1; Conclusion]
- **监督：** MASS挑选代理不使用survival label；整个risk model是用患者结局监督训练，不能称为“无监督生存预测”。[Paper: Section 2.1; Section 3]
- **样本外范围：** 每个队列独立做队列内5折CV。六个队列扩大了疾病与来源范围，但论文没有训练于一个/多个队列、再直接测试另一个完全未见队列的跨队列迁移实验。[Paper: Section 3]
- **终点与人口：** 队列是回顾性内部CRC和TCGA多癌种；每位患者只用一张代表性肿瘤WSI。结果不直接代表临床决策效用或治疗获益。[Paper: Section 3]
- **计算效率：** 使用4096 tile固定预算，但没有报告与所有基线的头对头runtime和memory比较。[Paper: Conclusion]
- **解释性：** Figure 3的attention是4096个抽样tile上的稀疏图，不能解读成全slide精确空间定位；只展示代表病例。[Paper: Section 3.3; Figure 3]

**边界版结论：** 在论文给定的6个队列、固定4096 tile预算和队列内患者级五折协议下，TRIAGE-MIL的平均C-index高于所比较基线，并在各队列出现KM风险组分离；跨机构迁移、校准、效率优势及高阶关系的病理机制仍需额外证据。[Analysis: Table 1; Section 3.1; Conclusion]

## 12 作者明确承认的局限

| 局限 | 论文原文中的具体内容 | 作者提出的后续方向 | 来源 |
|---|---|---|---|
| 超参数敏感性评估不充分 | 因算力预算，没有做穷尽的超参数敏感性分析 | 系统测量图连接与过滤阈值的稳健性 | Conclusion |
| 计算成本比较不充分 | 没有与所有基线做头对头runtime和memory比较 | 评估复杂度和可扩展性 | Conclusion |
| 模态范围有限 | 当前只用WSI | 扩展多模态风险模型，以提升异质队列中的discrimination和calibration | Conclusion |

作者还把固定4096 tiles表述为计算与性能折中：更小预算会漏掉预后形态，更大预算的性能增益有限但内存成本明显增加。[Paper: Section 3]

## 13 批判性分析

| `[Analysis]` 观察 | 可能的问题或替代解释 | 为什么重要 | 如何检验 | 依据 |
|---|---|---|---|---|
| MASS四轴是代理分数，不是组织学真值 | UNI embedding的方差、模长比、局部变化未必对应MH/TR/MI/TD所暗示的病理概念；TD也只是embedding空间多样性 | “语义”标签可能被误读成组织区室标签 | 盲法病理标注各轴tile；测每轴富集的组织类别和跨病人一致性 | Section 2.1; Figure 2 |
| MASS按MH→TR→MI→TD顺序互斥分配 | 先选的轴会从候选池移除tile，后续配额拿到的样本依赖顺序 | 轴标签可能是算法路径标签，而非样本固有类别 | 固定预算和分数，比较不同轴顺序，报告tile重叠率、各轴构成与C-index | Section 2.1 |
| Optuna以平均被选tile方差为proxy objective | 该目标可能自然偏向高方差tile，与“规则性”和覆盖稀有形态的轴目标拉扯 | 选样整体可能由优化目标主导，削弱四轴平衡解释 | 比较固定轴比例、不同proxy目标及仅MH选择；报告轴比例、方差、空间覆盖和 held-out C-index | Section 2.1; Table 2 |
| 质量阈值的可复现性不足 | 正文未定义Q的组合函数；异常度项写作`o_j>3.5`作为retention threshold，与“outlierness”及quality filtering含义不易一致 | 阈值方向会改变哪些tile进入Xclean | 对照作者代码、补充材料或作者说明；统计每步筛掉比例并做阈值敏感性 | Section 2.1 |
| 六个队列并不等于跨队列外部测试 | 每个cohort分别做5-fold CV，未见跨队列模型转移 | 病种间mean C-index高不能证明部署时遇到新中心仍稳 | leave-one-cohort/site-out训练测试，固定预处理及选样协议 | Section 3 |
| 平均性能提升没有配对显著性/校准证据 | Table 1报告5折均值和标准差；KM有p<0.05，但没有为不同模型的C-index差异给出配对检验或置信区间 | 小幅平均提升的稳定性和绝对风险可靠性未知 | 病人级bootstrap或跨折配对差异区间；增加校准曲线、Brier/time-dependent calibration | Table 1; Section 3.1; Conclusion |
| 定性图不足以建立生物解释 | Figure 3为代表病例，attention只在抽样tile上显示；没有病理专家盲评或独立分子空间验证 | 注意力热区容易被当成机制证据 | 多病理医师盲评、跨患者复现、与独立空间组学/区室标注对照 | Section 3.3; Figure 3 |
| 模型可复现信息有限 | 主文没有明确生存loss、Q公式、完整超图层数/训练细节；部分超参值也未列出 | 独立复现可能需依赖代码 | 与作者代码逐项核对并记录偏差；论文补充明确objective和selection configuration | Sections 2–3 |

## 14 可以带走的知识

### Agent-derived knowledge candidates

1. **把“选样”作为一个可单独检验的模型组件。** 固定K后，性能差异可以来自覆盖哪些区域，而不仅是aggregator结构。本文Table 2的`w/o MASS`与`w/o relational`可以把这两个来源初步分开。[Paper: Table 2]
2. **语义分组可以作为关系结构的先验。** MASS标签进入超图建边，不只用于采样；分组既定义候选实例，也控制跨组/组内关系。[Paper: Section 2.2]
3. **超边适合表达集合级关系。** 一条containment或邻近超边可共同包含多个tile，让多个组织区域共同传消息；但“能表达”不等于“已验证某种生物机制”。[Paper: Section 2.2]
4. **固定实例预算是方法比较的一部分。** 同一K帮助解释不同采样/聚合方法，但如果预算选择和真实推理成本不报告，不能据此得出效率优势。[Paper: Section 3; Conclusion]

## 15 与已有知识/你当前工作的联系

### 与你此前分享的C+V+S局部Niche路线

- `[User]` 你此前的工作以细胞为中心，用真实物理半径建立邻域，抽取细胞组成C、H&E/CONCH视觉V和置换校正的空间关系S，再聚类为Niche；你也观察到平衡抽样可能偏离患者自然组织分布。
- `[Analysis]` TRIAGE-MIL的采样单位是patch/tile，目的是患者级risk prediction；你的是中心细胞邻域，目标是发现局部组织状态。可以借鉴“固定预算下有意识地覆盖不同变化模式”，但不能直接把它的MH/TR/MI/TD公式套到CONCH或细胞邻域上。embedding空间、物理尺度和抽样目标都不同。
- `[Analysis]` 你的置换校正S回答“局部细胞排列是否超出组成所能解释的预期”；MASS的MI代理回答“邻近tile的MH分数变化是否较大”。两者都涉及空间异质性，但前者是条件化的cell-type pair统计，后者是patch embedding分数的局部变化，不能互换。
- `[Analysis]` 更合理的借鉴点可能是两阶段：先控制每位患者、每种尺度的样本覆盖，再在固定下来的邻域/Niche表示上比较pairwise与高阶关系；并且把采样概率或自然丰度单独保留，避免“被选中的比例”冒充“整张切片的比例”。

### 外部文献连接状态

`[Paper-framed; external verification not performed]` 论文引用了Hypergraph Neural Networks、Hypergraph Convolution and Hypergraph Attention等工作作为方法背景，但本卡没有独立核验这些工作的具体边界、优劣或优先权；因此以下研究方向不作“新颖性”判断。[Paper: References 21–22]

## 16 研究想法

### Agent-derived research candidates

#### Candidate 1：把多轴选样改造成“覆盖审计”，而不是直接给Niche命名

- **来源观察：** 你的100例分析中每位患者抽样中心数范围15–100，且此前已注意到五类中心细胞均衡抽样可能偏离自然组织比例；本文把抽样本身作为固定预算下的设计问题。[User: earlier C+V+S report; Paper: Section 2.1]
- **假设：** 固定每位患者相同的邻域预算时，按C/V/S变化覆盖选取邻域，并保留抽样概率，可以提升不同患者、不同Niche形态的覆盖稳定性，同时不把选择频率误当自然丰度。[Hypothesis]
- **与本文的差异：** 将MASS的“多轴覆盖”思想迁移到cell-centered neighborhoods；不直接使用本文UNI embedding上的MH/TR/MI/TD分数，也不把选样轴标签当组织学真值。[Analysis]
- **初始实验：** 在相同患者、半径与每例K预算下比较当前中心细胞均衡抽样、均匀空间抽样、C/V/S分层抽样；把被选概率用于估计患者级Niche丰度。
- **如何验证：** 患者分组重复抽样/交叉验证；比较Niche assignment ARI、类别患者覆盖、患者级丰度对高密度参考抽样的偏差、C/V/S分布覆盖和计算时间。固定所有聚类参数及特征预处理。
- **可能失败：** (1) 多轴选样只保留极端邻域，牺牲常见组织的自然比例；(2) 用模型输入C/V/S选择样本再用同一组特征证明Niche结构，形成循环解释；(3) 逆概率权重在稀有抽样区方差很大。
- **创新状态：** candidate idea；创新性未查（unverified）。

#### Candidate 2：冻结Niche后比较患者层面的成对与高阶共现

- **来源观察：** 本文去掉关系传播后mean C-index从0.685降至0.660；你的工作已有19类Niche及患者级丰度/覆盖信息，但当前的Niche discovery与patient-level survival预测是不同层次的问题。[Paper: Table 2; User: earlier C+V+S report]
- **假设：** 在固定Niche定义后，患者切片内多个Niche的空间共现/跨区室组合，可能包含超过单类丰度及简单pairwise关系的生存排序信息。[Hypothesis]
- **与本文的差异：** 节点改为冻结后的Niche或局部邻域表征；超边由同一患者WSI中的空间接触/同尺度共现定义，避免把本文MASS轴标签直接当你的Niche标签。
- **初始实验：** 在有结局且未参与Niche定义的患者上比较三种patient-level表示：仅Niche abundance、Niche pairwise co-occurrence、hyperedge higher-order co-occurrence。按患者分组做nested CV，特征选择与风险模型调参只在训练折进行。
- **如何验证：** C-index及患者级bootstrap区间；训练阈值KM分组作为补充；若有足够数据再报告校准。拆分单位必须是患者，且同一WSI的重叠邻域不得跨训练/测试。
- **可能失败：** (1) 剩余患者数或事件数不足以训练超图模型；(2) 超边编码抽样密度、切片面积或阶段差异而非Niche交互；(3) Niche定义与风险评估共用数据造成选择偏差。
- **创新状态：** candidate idea；创新性未查（unverified）。

#### Candidate 3：检验“轴标签”是否依赖MASS顺序和proxy目标

- **来源观察：** 本文按MH→TR→MI→TD顺序互斥分配tile，轴比例又以平均selected-tile variance为proxy调优；这会使后选轴及其标签依赖前面步骤。[Paper: Section 2.1]
- **假设：** 如果MASS标签代表稳定的不同形态模式，合理改变分配顺序或proxy objective后，选中的tile总体覆盖和下游风险应相对稳定；若大幅变化，结果更可能依赖启发式排序。[Hypothesis]
- **与本文的差异：** 这是对MASS模块的压力测试，不改其总预算K或下游超图架构。
- **初始实验：** 固定WSI、embedding、K=4096和其余超参，比较原序、循环移位顺序、不同axis ordering，以及variance proxy和固定轴比例；记录每轴样本量/重叠/空间覆盖。
- **如何验证：** 患者级五折，报告tile-set Jaccard、axis标签一致性、平均C-index变化及每队列结果；所有顺序选择必须在训练折内完成。
- **可能失败：** (1) 不同顺序带来不同选中tile，但风险预测对tile替换不敏感；(2) 轴之间有天然相关，稳定性定义不唯一；(3) 结果波动主要来自小队列/折数而不是顺序。
- **创新状态：** candidate idea；创新性未查（unverified）。

