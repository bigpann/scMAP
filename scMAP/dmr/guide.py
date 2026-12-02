"""Chinese reading notes shared by notebook previews and the offline figure guide."""
from html import escape
from pathlib import Path
import pandas as pd


# Relative PNG path, question, how to read, interpretation, source table.
FIGURES = [
    ('01_cohort/qc', '各文件贡献了多少细胞，峰覆盖如何？',
     '上下两幅共用文件顺序。上方柱高是有效细胞事件数，下方箱体汇总该文件所有有效细胞的检出峰数。',
     '先找细胞特别少的文件，再看它的箱体是否也整体偏低。两者分别反映细胞数量和单细胞峰覆盖；诊断之间若覆盖差异大，后面的分类结果要按覆盖程度读。',
     'manifest_qc'),
    ('03_lipids/shared_peaks', '三种白血病相对健康的共同变化是什么？',
     '一行一个峰，一列一种疾病；颜色是该病相对健康供体的平均对数强度差。行按合并检验 q 值排序，行末标注脂质类别。',
     '三列同向才是共同变化。合并检验把三个病种的证据加权合成，比要求各自显著更容易检出真实共性。',
     'shared_evidence'),
    ('03_lipids/class_markers', '三类各自的 marker 是哪几个峰？',
     '一列一个病种，一行一个候选峰；横轴是该峰在患者水平上的相对信号（log10），彩色点是本类患者，灰点是其余患者，'
     '虚线是其余患者的中位数。只保留本类高于其余两类的峰，右侧 AUC 是这个峰把本类患者排到其他人前面的比例，0.5 等于抛硬币。',
     '彩色点整体落在虚线右侧越干净、AUC 越接近 1，这个峰越像 marker。同一个峰可以在两个病种里同时入选——'
     '一类高、另一类低本来就是同一件事的两面，看方向即可。',
     'class_markers'),
    ('03_lipids/class_share', '变化落在哪些脂质类别上？',
     '每类是单一注释峰强度之和占已注释脂质总信号的比例；箱线为患者分布，点为单个患者。',
     '看同一病种相对健康的整体高低，再看患者间重叠。类别水平会稀释具体峰的信号，它回答“哪一类变了”，不是“哪个峰变了”。',
     'class_contrasts'),
    ('04_joint/joint_space', '四组细胞放在同一个空间里，混合表型落在哪里？',
     '上排是全部细胞的 PCA 与 UMAP（不抽样），颜色是四个组。下排左：每位混合患者的最近纯品邻域组成，行末字母是自动判定的归属模式（A 偏向单一疾病、B 混合、C 都不靠）。下排右：无监督簇里各组的占比。',
     '图上一条条细丝是患者，不是疾病——同一位患者的细胞彼此最像，所以先抱团。不要读成“四个疾病簇”，要看混合细胞落在哪种颜色之间。三种颜色都占一定比例是 B 模式，单一颜色超过 60% 是 A 模式，都不高是 C 模式。阈值人为设定，正式结论请看连续占比表。',
     'mpal_neighbour_share'),
    ('05_models/model_comparison', '换一个模型会更好吗？',
     '横轴是 33 位纯品患者按患者分组的 5 折准确率，纵轴是 17 位混合表型的 T/髓与 B/髓判别 AUC。每点一个模型，红点是最终采用的逻辑回归。',
     '点越靠右上越好。kNN 的横轴最高但纵轴最低：17 位混合表型里 T/髓 13 位、B/髓 4 位，准确率被多数类拉高，AUC 不受这个影响。因此按 AUC 与平衡准确率选，而不是按横轴选。',
     'model_comparison'),
    ('05_models/model_importance', '模型实际依赖哪些物质？',
     '左：逻辑回归在标准化后的权重，即一个峰变化 1 个标准差对三类的推动。右：实线是把最强的前 k 个峰一起在留出折里打乱后，患者级准确率的均值（阴影为五折范围）；棕色点划线是这 k 个峰占全部权重的累计比例。',
     '权重有正负：正值把细胞推向该病种，负值推离。右图回答“模型是不是压在这几个峰上”——曲线掉得越快、越接近 1/3 的随机线，说明峰越关键；点划线越陡，说明权重越集中。',
     'model_coef'),
    ('05_models/final_model', '最终模型在两个层面的表现如何？',
     '左：33 位纯品患者按患者分组做 5 折的混淆矩阵。中：三个谱系的召回率与总体准确率，括号内为 95% 区间。右：17 位混合表型的 ROC 曲线。',
     '左图按行读，对角线除以该行总数就是召回率。右图只看排序能力（AUC），不要用准确率判断——T/髓 13 位、B/髓 4 位，准确率会被多数类主导。',
     'validation_summary'),
]


def _finding(key, folder):
    if key == '01_cohort/qc':
        qc = pd.read_csv(folder/'manifest_qc.csv', index_col='run')
        return (f'本批 {len(qc)} 个文件共 {qc.valid.sum():,} 个有效事件。'
                f'{qc.valid.idxmin()} 最少（{qc.valid.min():,}），{qc.valid.idxmax()} 最多（{qc.valid.max():,}）。')
    if key == '03_lipids/shared_peaks':
        shared = pd.read_csv(folder/'shared_evidence.csv')
        counts = shared.tier.value_counts()
        return (f'导出矩阵的 {len(shared)} 个峰中，主证据 {int(counts.get("primary", 0))} 个、'
                f'候选 {int(counts.get("candidate", 0))} 个达到共同方向与效应下限。')
    if key == '03_lipids/class_markers':
        table = pd.read_csv(folder/'class_markers.csv')
        best = table.sort_values('auc', ascending=False).groupby('group').head(1)
        return '；'.join(f"{r.group} 最强 {r.feature}（AUC {r.auc:.2f}，{'升高' if r.direction == 'up' else '降低'} {abs(r.fold - 1) * 100:.0f}%）"
                         for r in best.itertuples()) + '。'
    if key == '03_lipids/specific_peaks':
        spec = pd.read_csv(folder/'specific_peaks.csv', index_col=0)
        strong = (spec.abs() >= .3).sum()
        return '各病种 |效应|≥0.3 的专属峰数：' + '、'.join(f'{g} {int(v)}' for g, v in strong.items()) + '。'
    if key == '03_lipids/class_share':
        cls = pd.read_csv(folder/'class_contrasts.csv', index_col=0)
        lyso = cls[cls.feature.eq('LysoPC') & cls.right.eq('Healthy')]
        if lyso.empty:
            return ''
        parts = [f'{row.left} {row.effect*100:+.1f} 个百分点（q={row.q:.3f}）'
                 for row in lyso.itertuples()]
        return 'LysoPC 占比相对健康：' + '、'.join(parts) + '。'
    if key == '05_models/model_comparison':
        table = pd.read_csv(folder/'model_comparison.csv', index_col=0)
        top = table.sort_values('patient', ascending=False).iloc[0]
        pick = table[table.model.eq('logistic')].iloc[0]
        return (f'患者级准确率最高的是 {top.model}（{top.patient:.1%}），但它的 MPAL AUC 只有 '
                f'{top.mpal_auc:.3f}；最终采用逻辑回归（准确率 {pick.patient:.1%}，'
                f'AUC {pick.mpal_auc:.3f}），因为 17 位混合表型中 T/髓 13 位、B/髓 4 位，'
                f'准确率会被多数类拉高，AUC 不会。')
    if key == '05_models/model_importance':
        coef = pd.read_csv(folder/'model_coef.csv', index_col=0)
        weight = coef.drop(columns=[c for c in coef.columns if c.startswith('Unnamed')],
                           errors='ignore').abs().max(axis=1).sort_values(ascending=False)
        return f'权重绝对值最大的是 {weight.index[0]}（{weight.iloc[0]:.2f} 个标准差）。'
    if key == '05_models/final_model':
        row = pd.read_csv(folder/'validation_summary.csv', index_col=0).iloc[0]
        return (f'纯品 {int(row.correct)}/{int(row.patients)} 判对（{row.accuracy:.1%}，'
                f'95% 区间 {row.ci_low:.0%}–{row.ci_high:.0%}）；MPAL 的 T/髓与 B/髓判别 '
                f'AUC {row.mpal_auc:.3f}，平衡准确率 {row.mpal_balanced_accuracy:.3f}。')
    return ''


def notebook_caption(path):
    from IPython.display import Markdown, display
    key = f'{path.parent.name}/{path.stem}'
    for i, (name, question, reading, interpretation, _) in enumerate(FIGURES, 1):
        if name == key:
            display(Markdown(f'**图 {i}　{question}**\n\n{reading}\n\n{interpretation}\n\n'
                             f'{_finding(key, path.parent)}'))
            return


def write_guide(root):
    sections = []
    for i, (name, question, reading, interpretation, table) in enumerate(FIGURES, 1):
        if not (root / (name + '.png')).is_file():
            continue
        csv = Path(name).with_name(table + '.csv').as_posix()
        sections.append(f'<section><h2>图 {i}　{escape(question)}</h2><p>{escape(reading)}</p>'
                        f'<img src="{name}.png" alt="{escape(question)}"><p>{escape(interpretation)}</p>'
                        f'<p><strong>{escape(_finding(name, (root/name).parent))}</strong></p>'
                        f'<a href="{csv}">查看数据表 · {table}.csv</a></section>')
    page = root / '读图指南.html'
    page.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                    '<meta name="viewport" content="width=device-width, initial-scale=1">'
                    '<title>白血病单细胞脂质组 · 读图指南</title>'
                    '<style>body{max-width:1080px;margin:auto;padding:2rem;font:16px/1.7 system-ui}'
                    'img{max-width:100%;height:auto}section{border-top:1px solid #ccc;margin:2rem 0}'
                    'a{color:#27686b}</style><h1>白血病单细胞脂质组 · 读图指南</h1>'
                    + ''.join(sections) + '</html>', encoding='utf-8')
    return page
