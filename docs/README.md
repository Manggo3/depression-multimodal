# Documentation Structure

## Directory Layout

```
docs/
├── README.md                    # This file
├── 实验规范.md                  # Experiment standards (existing)
├── 项目概览.md                  # Project overview (existing)
│
├── templates/                   # Document templates
│   ├── TEMPLATE_experiment_plan.md
│   ├── TEMPLATE_experiment_log.md
│   └── TEMPLATE_experiment_report.md
│
├── experiments/                 # Experiment documents
│   └── pose/                    # Pose modality experiments
│       ├── EXP-POSE-20260701-001_plan.md
│       ├── EXP-POSE-20260701-001_log.md
│       └── RPT-POSE-20260701-001_report.md
│
└── {other existing docs...}
```

## Naming Conventions

### Templates

- Pattern: `TEMPLATE_experiment_{type}.md`
- Types: `plan`, `log`, `report`

### Experiment Documents

| Type | Pattern | Example |
|------|---------|---------|
| Plan | `EXP-{MODALITY}-{YYYYMMDD}-{SEQ}_plan.md` | EXP-POSE-20260701-001_plan.md |
| Log | `EXP-{MODALITY}-{YYYYMMDD}-{SEQ}_log.md` | EXP-POSE-20260701-001_log.md |
| Report | `RPT-{MODALITY}-{YYYYMMDD}-{SEQ}_report.md` | RPT-POSE-20260701-001_report.md |

### Modalities

- `POSE` - Pose/skeleton
- `FACE` - Facial expression
- `AUDIO` - Speech/audio
- `TEXT` - Text/transcript
- `FUSION` - Multimodal fusion

## Usage

### Create Experiment Plan

```bash
python scripts/utils/create_experiment_doc.py \
  --type plan \
  --id EXP-POSE-20260701-002 \
  --name "EmotionTalk ST-GCN Baseline" \
  --output-dir docs/experiments/pose
```

### Create Experiment Log

```bash
python scripts/utils/create_experiment_doc.py \
  --type log \
  --id EXP-POSE-20260701-002 \
  --name "EmotionTalk ST-GCN Baseline" \
  --output-dir docs/experiments/pose
```

### Create Experiment Report

```bash
python scripts/utils/create_experiment_doc.py \
  --type report \
  --id RPT-POSE-20260701-001 \
  --name "EmotionTalk Pose Recognition Summary" \
  --output-dir docs/experiments/pose
```

## Workflow

1. **Plan**: Create experiment plan using template
2. **Execute**: Run experiment, record in log
3. **Report**: Summarize results in report
4. **Archive**: Keep all documents for reference

## Existing Documents

The following documents already exist and should be preserved:

- `实验规范.md` - Overall experiment standards
- `项目概览.md` - Project overview
- `数据准备.md` - Data preparation guide
- `标签对应关系表.md` - Label mapping table
- `评测完成报告.md` - Evaluation completion report
- Other research documents
