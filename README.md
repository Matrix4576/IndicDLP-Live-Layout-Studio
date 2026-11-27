<div align="center">

# IndicDLP Live Layout Studio

### An interactive, multilingual system for document layout parsing of Indic and English pages, with multi-scale inference and ensemble fusion of deep detectors

</div>

---

## Abstract

Document layout parsing, the task of locating and classifying the structural regions of a page (headlines,
paragraphs, figures, tables, page furniture and so on), is the first step of almost every document digitisation
pipeline. For Indian-language documents the task is difficult: scripts are visually complex, pages are often
multi-column and mixed-script, and a large share of archival material is degraded. The recent **IndicDLP** dataset
and its fine-tuned detectors address this with 119,806 annotated pages in 11 Indic languages and English and a
42-class label schema, but the models are released as research checkpoints with no end-user interface.

This work presents **IndicDLP Live Layout Studio**, a web application that makes those detectors usable and
inspectable. It (i) runs two document layout detectors (YOLOv10x and DocLayout-YOLO) behind one unified
interface; (ii) adds a **multi-scale inference** stage and an **ensemble fusion** stage based on Weighted Boxes
Fusion, which combine the outputs of several passes or several models into a single, more complete prediction;
(iii) animates the detection process in real time so that the behaviour of each model can be observed region by
region; and (iv) renders the 42 region classes in **12 languages**, with colour-coded, exportable results (annotated
PNG and structured JSON). Qualitative results on a Bengali newspaper of 1872 and an English newspaper of 1931 show
that the system recovers the masthead, date line, columns, headlines, photograph and advertisements of heavily
degraded historical pages.

**Keywords:** document layout analysis, Indic scripts, object detection, YOLOv10, DocLayout-YOLO,
weighted boxes fusion, multilingual user interface, Streamlit.

---

## Contents

1. [Introduction](#1-introduction)
2. [Background and related work](#2-background-and-related-work)
3. [Dataset and label schema](#3-dataset-and-label-schema)
4. [System design](#4-system-design)
5. [Methodology](#5-methodology)
6. [Input and output specification](#6-input-and-output-specification)
7. [Experiments and results](#7-experiments-and-results)
8. [Installation and usage](#8-installation-and-usage)
9. [Limitations and future work](#9-limitations-and-future-work)
10. [Project structure](#10-project-structure)
11. [References](#11-references)

---

## 1. Introduction

### 1.1 Problem statement

Given a page image *I*, **layout parsing** produces a set of regions *R = {(báµ¢, cáµ¢, sáµ¢)}*, where *báµ¢ = (xâ‚, yâ‚, xâ‚‚, yâ‚‚)* is
an axis-aligned bounding box, *cáµ¢* is a class from a fixed label set (here 42 classes) and *sáµ¢ âˆˆ [0, 1]* is a
confidence score. The output is the structural skeleton on which later stages (OCR, reading-order recovery, table
and figure extraction, accessibility tagging, search indexing) depend.

### 1.2 Motivation

- **Script and language diversity.** India has many scripts and languages. Models trained mostly on English
  scientific papers transfer poorly to them.
- **Domain diversity.** Newspapers, textbooks, exam papers, forms, notices and magazines have very different layouts.
- **Degradation.** Archival scans show ink bleed, stains, skew and low contrast (see the 1872 and 1931 samples in
  [Section 7](#7-experiments-and-results)).
- **Usability gap.** Research checkpoints are hard to run, compare and inspect. A researcher or archivist should be
  able to drop in a page and see what each model finds, and why a prediction might be wrong.

### 1.3 Contributions

1. A **single web interface** over two document layout detectors with automatic detection of which models are installed and available.
2. A **multi-scale inference** stage that fuses predictions from two input resolutions per model to recover small
   and faint regions.
3. An **ensemble fusion** stage that merges the predictions of both models with Weighted Boxes Fusion.
4. A **live, animated reveal** of detections with a feed, counters and timing, intended for demonstration and for
   building intuition about model behaviour.
5. **Localised region names** for all 42 classes in English and 11 Indic languages, switchable without re-running
   inference.
6. **Export** of results as full-resolution annotated images and structured JSON, plus a per-model comparison table
   and per-class statistics.

---

## 2. Background and related work

**IndicDLP.** A foundational dataset for multi-lingual and multi-domain layout parsing, with detectors fine-tuned
on it. This project uses those released checkpoints unchanged.

**YOLOv10.** A real-time, single-stage object detector that removes the need for non-maximum suppression at
inference by using consistent dual assignments during training (Wang et al., NeurIPS 2024). In this project the
YOLOv10x checkpoint was pretrained on a large synthetic layout corpus and then fine-tuned on IndicDLP.

**DocLayout-YOLO.** A YOLOv10-derived detector specialised for documents, using a Global-to-Local Controllable
Receptive Module to handle both page-level structure and small regions (Zhao et al., 2024).

**Weighted Boxes Fusion (WBF).** An ensembling method for detectors (Solovyev et al., 2021). Unlike NMS, which
discards overlapping boxes, WBF clusters overlapping boxes of the same class and *averages their coordinates
weighted by confidence*, which usually gives better localisation. It is used here both for multi-scale and for
multi-model fusion.

---

## 3. Dataset and label schema

The models were trained on **IndicDLP** (statistics below are as published for the dataset):

| Property | Value |
|---|---|
| Pages | 119,806 high-resolution images |
| Annotations | 1,856,241 rectangular layout regions |
| Languages | 11 Indic languages + English |
| Domains | 12 (novels, textbooks, magazines, acts and rules, research papers, manuals, brochures, syllabi, question papers, notices, forms, newspapers) |
| Sources | Digitally born and scanned documents |
| Labels | 42 physical and logical region classes |
| Annotation tool | Shoonya (open source, built on Label Studio) |

```mermaid
pie showData title Language share of IndicDLP pages (%)
    "Tamil" : 9.3
    "English" : 9.1
    "Malayalam" : 8.9
    "Assamese" : 8.6
    "Gujarati" : 8.6
    "Hindi" : 8.6
    "Kannada" : 8.5
    "Marathi" : 8.5
    "Odia" : 8.2
    "Bengali" : 7.6
    "Telugu" : 7.2
    "Punjabi" : 6.9
```

```mermaid
pie showData title Domain share of IndicDLP pages (%)
    "Novels" : 11
    "Textbooks" : 10.9
    "Magazines" : 10.6
    "Acts and Rules" : 10
    "Manuals" : 9.6
    "Research papers" : 9.4
    "Brochures" : 8.4
    "Syllabi" : 6.8
    "Question papers" : 6.5
    "Newspapers" : 5.7
    "Forms" : 5.6
    "Notices" : 5.4
```

## 4. System design

### 4.1 Architecture

The system is a single-process Streamlit application. The user interface, the model registry, the inference
engine, the fusion module, the localisation module and the exporters are separate layers.

```mermaid
flowchart TB
    subgraph UI["Presentation layer (Streamlit)"]
        U1["Image upload / sample gallery"]
        U2["Sidebar: models, language, thresholds"]
        U3["Animated scan + live reveal"]
        U4["Results: table, chart, annotated page"]
    end

    subgraph CORE["Inference layer"]
        R["Model registry<br/>status + weights check"]
        L["Cached model loader<br/>st.cache_resource"]
        P["predict_once<br/>unified detection format"]
        MS["Multi-scale boost<br/>2 passes per model"]
        F1["Weighted Boxes Fusion<br/>per model"]
        F2["Ensemble Fusion<br/>across models"]
        RO["Reading-order sort"]
    end

    subgraph MODELS["Detectors (IndicDLP checkpoints)"]
        M1["YOLOv10x<br/>Ultralytics"]
        M2["DocLayout-YOLO"]
    end

    subgraph OUT["Output layer"]
        O1["Interactive annotated page<br/>12-language labels"]
        O2["Annotated PNG"]
        O3["Detections JSON"]
    end

    I18["i18n.py<br/>42 classes x 12 languages"]

    U1 --> P
    U2 --> R
    R --> L
    L --> M1
    L --> M2
    M1 --> P
    M2 --> P
    P --> MS --> F1 --> RO --> U3
    RO --> F2 --> RO
    U3 --> U4
    U4 --> O1
    U4 --> O2
    U4 --> O3
    I18 --> O1
    I18 --> U3
```

### 4.2 Components

| Component | File | Responsibility |
|---|---|---|
| Application and UI | `app.py` | Sidebar controls, animations, orchestration, results view, exports |
| Model registry | `app.py` (`MODELS`) | Names, checkpoint files, expected sizes, availability checks |
| Inference engine | `app.py` (`predict_once`, `run_model`) | Runs a model and converts its output to one common format |
| Fusion | `app.py` (`fuse`) | Weighted Boxes Fusion for scales and for models |
| Localisation | `i18n.py` | Names of all 42 classes in 12 languages |
| Model code | `doclayout-yolo/` | Upstream implementation required by the DocLayout-YOLO checkpoint |

### 4.3 Interaction sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant Eng as Inference engine
    participant Mod as Detector (YOLOv10x / DocLayout-YOLO)
    participant Fus as Fusion (WBF)

    User->>UI: Upload page or pick sample
    User->>UI: Set models, thresholds, language
    User->>UI: Press "Scan and detect"
    UI->>UI: Play scan animation
    loop for each enabled model
        UI->>Eng: run_model(page, config)
        Eng->>Mod: predict at size S1
        Mod-->>Eng: boxes, classes, scores
        opt Multi-scale boost on
            Eng->>Mod: predict at size S2
            Mod-->>Eng: boxes, classes, scores
            Eng->>Fus: merge the two passes
            Fus-->>Eng: fused boxes
        end
        Eng-->>UI: detections in reading order
        UI-->>User: reveal boxes one by one + live feed
    end
    opt two or more models ran and fusion on
        UI->>Fus: merge all models
        Fus-->>UI: ensemble detections
        UI-->>User: reveal ensemble result
    end
    UI-->>User: table, per-class chart, annotated pages
    User->>UI: Change language
    UI-->>User: relabel instantly, no re-inference
    User->>UI: Download PNG / JSON
```

---

## 5. Methodology

### 5.1 End-to-end pipeline

```mermaid
flowchart LR
    A([Page image]) --> B[Convert to RGB]
    B --> C{For each<br/>enabled model}
    C --> D["Pass 1<br/>imgsz = S"]
    C --> E{"Multi-scale<br/>boost on and<br/>model is YOLO-type?"}
    E -- yes --> F["Pass 2<br/>imgsz = S2"]
    E -- no --> G
    D --> G["WBF of passes<br/>IoU 0.60"]
    F --> G
    G --> H["Reading-order sort"]
    H --> I[("Per-model<br/>detections")]
    I --> J{"2 or more<br/>models and<br/>fusion on?"}
    J -- yes --> K["Ensemble WBF<br/>IoU 0.55"]
    K --> L[("Ensemble<br/>detections")]
    J -- no --> M
    I --> M["Render: overlay, table,<br/>chart, PNG, JSON"]
    L --> M
```

### 5.2 Detection and common format

Every model, whatever its framework, is wrapped so that it returns the same record per region:
`{box: (x1, y1, x2, y2), conf, cls, label}`. The YOLO-type models are called through their predict API with the user's
confidence threshold, NMS IoU and inference size. Their results are converted to one common format for fusion, rendering and export.

### 5.3 Multi-scale boost

Small or faint regions (page numbers, folios, captions, datelines) are easily missed at a single resolution. When
the boost is enabled, each YOLO-type model is run twice: at the chosen size *S* (default 1024 px, the size used in
training) and at a second size *Sâ‚‚* (1280 px, or 1024 px if *S* is already 1280). The two prediction sets are fused as
described below.

### 5.4 Weighted Boxes Fusion

Boxes are normalised to [0, 1] by the page width and height. For each class, boxes from all input sets are
clustered when their IoU exceeds a threshold (0.60 for scales, 0.55 for models). A fused box is the
confidence-weighted average of the cluster:

```
x_fused = ( Î£áµ¢ sáµ¢ Â· xáµ¢ ) / ( Î£áµ¢ sáµ¢ )        (same for yâ‚, xâ‚‚, yâ‚‚)
s_fused = max over the cluster of sáµ¢         (conf_type = "max")
```

Predictions below the user's confidence threshold are dropped before fusion (`skip_box_thr`). Compared with NMS, this
uses information from every contributing box rather than keeping only one, which tends to tighten localisation when
models agree and keeps a region when only one model finds it.

### 5.5 Ensemble fusion

The same procedure is applied across the per-model results. The ensemble is therefore a *recall-oriented union with
averaged geometry* of the individual models, and is shown as its own result tab so it can be compared with each
constituent.

### 5.6 Reading order

Detections are sorted by the vertical position of their top edge, quantised into bands of 40 px, and then by their
left edge. This gives a natural top-to-bottom, left-to-right ordering used for the live reveal and for the JSON
output. It is a lightweight heuristic and is not a full reading-order model (see
[Limitations](#9-limitations-and-future-work)).

### 5.7 Localisation

Class names are stored once in English (the labels the models emit) and mapped to the other 11 languages by
`i18n.py` at display time. Since only the display string changes, switching language never triggers inference.
The translations are concise conventional layout terms intended for display and should be reviewed by a native
speaker before formal use.

### 5.8 Engineering details

- **Caching:** loaded models are cached with `st.cache_resource`, so only the first scan pays the load and GPU
  warm-up cost.
- **Device selection:** CUDA is used when available, otherwise the CPU.
- **Robust weights handling:** each checkpoint is checked against its expected file size, so a partial download is
  reported instead of crashing the app.

---

## 6. Input and output specification

### 6.1 Input

| Item | Details |
|---|---|
| Formats | PNG, JPG / JPEG, BMP, WebP |
| Source | Browser upload, or the sample gallery (`data/examples/`, `fig/images/`) |
| Content | One page per run, in any supported language or domain |
| Resolution | Arbitrary. The models see the page at the *Inference size* (default 1024 px); exports use the original resolution |

### 6.2 Output

For every model, and for the ensemble, the system produces:

1. **Interactive annotated page.** Colour-coded boxes with labels in the chosen language and confidence on hover.
2. **Annotated PNG** at full resolution, labelled `class score` in English. On pages with more than 30 regions,
   `paragraph` labels are omitted to keep the image readable.
3. **Detections JSON**, one object per region in reading order:

```json
[
  {
    "box": [112.4, 530.0, 705.8, 1190.2],
    "conf": 0.9612,
    "cls": 21,
    "label": "paragraph",
    "name_local": "paragraph"
  }
]
```

| Field | Meaning |
|---|---|
| `box` | `[x1, y1, x2, y2]` in pixels of the original image |
| `conf` | Confidence score in [0, 1] |
| `cls` | Class index 0 to 41 |
| `label` | Class name in English |
| `name_local` | Class name in the selected display language |

The values shown are illustrative.

### 6.3 Configurable parameters

| Parameter | Role | Default |
|---|---|---|
| Models | Which detectors run | YOLOv10x, DocLayout-YOLO |
| Multi-scale boost | Second inference size, fused with the first | On |
| Ensemble fusion | Fuse all models into one result | On |
| Confidence threshold | Minimum score kept | 0.25 |
| NMS IoU | Duplicate-removal overlap threshold | 0.70 |
| Inference size | Input resolution (640, 800, 1024, 1280) | 1024 |
| Region-name language | One of 12 | English |
| Reveal speed | Animation pace only | Normal |

---

## 7. Experiments and results

### 7.1 Benchmark accuracy of the detectors

The accuracy figures below are **the published figures** for the checkpoints on the IndicDLP
benchmark (COCO-style mAP averaged over IoU 0.50 to 0.95). They are not re-measured in this project, which
contributes the inference, fusion and interface layers rather than new training.

| Model | mAP[50:95] |
|---|---|
| YOLOv10x | 57.7 |
| DocLayout-YOLO | 54.5 |

```mermaid
xychart-beta
    title "Reported mAP[50:95] on IndicDLP (higher is better)"
    x-axis ["YOLOv10x", "DocLayout-YOLO"]
    y-axis "mAP[50:95]" 40 --> 60
    bar [57.7, 54.5, 53.1]
```

The ensemble stage has no published benchmark figure. Its effect can be inspected per page through the comparison
table in the app (regions found, classes found, average confidence, time).

### 7.2 Qualitative results

#### Test page 1: Bengali newspaper (*Amrita Bazar Patrika*, 20 June 1872)

| Input | Output |
|:---:|:---:|
| ![Input page: Bengali newspaper](assets/Test_Input_I.jpg) | ![Output: detected layout regions](assets/Test_Output_I.png) |

*Figure 1. Left: scanned input. Right: detected regions, labelled `class confidence`.*

The page is a 19th-century, low-contrast, three-column scan in Bengali script with a decorative masthead.
Observations:

- The ornate masthead is recognised as `flag` (0.93) and the surrounding banner area as `header` (0.78).
- Small page furniture is found despite its size: the registration note as `folio` (0.61), the volume and issue
  markers as `folio` (0.27 and 0.33) and the printed date line as `dateline` (0.49).
- Body columns are detected as `paragraph` with high confidence (0.91 to 0.96) in the clean regions. Lower scores
  (0.42 and 0.69) occur in the right-hand column, where the numbered legal text is more degraded and the layout is
  less regular.
- The small title under the masthead is detected as `section-title` (0.25), near the confidence threshold.

#### Test page 2: English newspaper (*The Tribune*, Lahore, 25 March 1931)

| Input | Output |
|:---:|:---:|
| ![Input page: English newspaper](assets/Test_Input_II.jpg) | ![Output: detected layout regions](assets/Test_Output_II.png) |

*Figure 2. Left: scanned input. Right: detected regions, labelled `class confidence`.*

This is a dense, high-density page with a photograph, mixed headline levels, narrow columns and several
advertisements. Observations:

- The masthead (`flag`, 0.92), the banner area (`header`, 0.88) and the date and issue lines (`folio`, `dateline`)
  are found.
- The photograph is located as `figure` (0.95) with its caption as `figure-caption` (0.55), showing that
  figure-caption pairing works on a halftone photograph.
- Headline hierarchy is resolved into `headline`, `sub-headline` and `section-title` boxes, with scores between
  about 0.25 and 0.57. These are the lowest scores on the page, which is expected because the headline levels differ
  mainly in size and weight.
- Advertisements are detected with 0.62 to 0.91 confidence; an `ordered-list` is found inside a text column.
- An ink blot on the scan does not stop neighbouring paragraphs from being detected.

### 7.3 Discussion

Across the two pages the pattern is consistent: large, visually distinctive regions (flag, figure, advertisement,
well-printed paragraphs) receive high scores, while hierarchy-dependent classes (headline vs sub-headline vs
section-title) and tiny page furniture receive lower scores. This is the same trade-off that the *Multi-scale boost*
and *Ensemble fusion* options are meant to address, and the app lets the user observe it directly by toggling them
and comparing the result tabs.

---

## 8. Installation and usage

This guide sets up the Streamlit application on Windows or macOS. You need Python, Git, internet access, and a Gemini API key for OCR. Layout detection works without a Gemini key; OCR and Label Studio JSON generation need at least one configured key. The app supports seven keys with round-robin use and failover.

### Step 1: Install prerequisites

- Install **Git** from <https://git-scm.com/downloads>.
- Install **Python 3.10 or newer** from <https://www.python.org/downloads/>. On Windows, select **Add Python to PATH**. Python 3.11 or 3.12 is recommended for the broadest ML package support.
- Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey).
- Allow at least 3 GB of free disk space for the environment and model weights. An NVIDIA GPU can accelerate inference on Windows/Linux; macOS and CPU-only machines are supported but slower.

Confirm Python and Git are available:

```text
git --version
python --version
```

On macOS, use `python3` in place of `python` if needed.

### Step 2: Clone the repository

```bash
git clone https://github.com/Matrix4576/IndicDLP-Live-Layout-Studio.git
cd IndicDLP-Live-Layout-Studio
```

Run all remaining commands from the project directory.

### Step 3: Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. Alternatively, use Command Prompt with `.venv\Scripts\activate.bat`.

**macOS (Terminal):**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

You should see `(.venv)` in the prompt. Keep this terminal open and use it for installation and launch.

### Step 4: Install PyTorch

PyTorch is installed separately because the right build depends on the computer. For a standard CPU install (recommended for macOS and CPU-only Windows):

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision
```

For an NVIDIA GPU, use the matching command from the [official PyTorch install selector](https://pytorch.org/get-started/locally/). For example, CUDA 12.8:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### Step 5: Install project dependencies

```bash
python -m pip install -r requirements.txt
```

This installs Streamlit, Ultralytics, DocLayout-YOLO, Gemini's client library, image processing, and fusion dependencies into `.venv`.

### Step 6: Configure Gemini API keys

Copy `.env.example` to `.env`, then replace at least `YOUR_GEMINI_API_KEY_1` with a key from Google AI Studio. Add up to seven distinct keys. Keep `.env` private; it is ignored by Git and must never be committed or shared.

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
notepad .env
```

**macOS:**

```bash
cp .env.example .env
open -e .env
```

The template has these entries:

```dotenv
GOOGLE_GEMINI_API_KEY_ONE=YOUR_GEMINI_API_KEY_1
GOOGLE_GEMINI_API_KEY_TWO=
GOOGLE_GEMINI_API_KEY_THREE=
GOOGLE_GEMINI_API_KEY_FOUR=
GOOGLE_GEMINI_API_KEY_FIVE=
GOOGLE_GEMINI_API_KEY_SIX=
GOOGLE_GEMINI_API_KEY_SEVEN=
```

Replace each placeholder for which you have a key; leave unused lines blank or remove them. Do not paste API keys into source code or README files. The app checks configured keys at startup and shows their status in the **Gemini API key event log** without displaying the secret values.

The OCR model defaults to **Gemini 3.1 Flash-Lite** (`gemini-3.1-flash-lite`). Choose **Gemini 3.8 Flash** (`gemini-3.8-flash`) from the persistent sidebar selector when desired. These are the two supported OCR choices. See the official [Gemini 3.1 Flash-Lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite) and [Gemini 3.8 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash) model references.

### Step 7: Download layout model weights

The checkpoints are not included in Git. Launching the app presents download buttons in the sidebar for missing weights, or download them manually:

| File | Detector | Approx. size |
|---|---|---:|
| `md2_PT_indicdlp_FT.pt` | YOLOv10x | 64 MB |
| `doclayout_yolo_indicdlp.pt` | DocLayout-YOLO | 161 MB |

**Windows (PowerShell):**

```powershell
New-Item -ItemType Directory -Force weights
curl.exe -L -C - -o weights/md2_PT_indicdlp_FT.pt "https://zenodo.org/records/15881917/files/md2_PT_indicdlp_FT.pt?download=1"
curl.exe -L -C - -o weights/doclayout_yolo_indicdlp.pt "https://zenodo.org/records/15881917/files/doclayout_yolo_indicdlp.pt?download=1"
```

**macOS:**

```bash
mkdir -p weights
curl -L -C - -o weights/md2_PT_indicdlp_FT.pt 'https://zenodo.org/records/15881917/files/md2_PT_indicdlp_FT.pt?download=1'
curl -L -C - -o weights/doclayout_yolo_indicdlp.pt 'https://zenodo.org/records/15881917/files/doclayout_yolo_indicdlp.pt?download=1'
```

The in-app download buttons are usually easiest. Interrupted manual downloads can be resumed with `-C -`.

### Step 8: Start the app

```bash
python -m streamlit run app.py
```

Open <http://localhost:8501>. To stop the server, press `Ctrl+C` in the terminal. Later, reopen a terminal in this folder, activate `.venv` using the command in Step 3, and run this command again.

### Step 9: Use the studio

1. Choose **Upload** to use a page image or **Sample gallery** to select an included example.
2. Choose layout detectors and settings in the sidebar, then press **Scan & detect**.
3. Review the animated detections, comparison table, class chart, and annotated page. Download PNG or JSON outputs as needed.
4. Change **Region names** in the sidebar to display labels in one of the 12 supported languages.
5. In the page's OCR panel, run Gemini OCR for a region or use batch OCR. The sidebar's **OCR model** remains selectable across reruns.
6. Use **Process all files and prepare ZIP** in the file manager for background processing of uploaded pages.

The Label Studio task export's `data.image` points to the corresponding filename in the Hugging Face `Matrix44/batch_03` dataset.

### Step 10: Troubleshooting

| Problem | Fix |
|---|---|
| `python` or `git` is not recognized | Install it, reopen the terminal, and check PATH. On macOS, try `python3`. |
| Activation is blocked in PowerShell | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. |
| `No module named ...` | Activate `.venv` and rerun `python -m pip install -r requirements.txt`. |
| Gemini reports a missing key | Check `.env` names and values, then restart Streamlit. At least one key is needed for OCR only. |
| Gemini key check reports quota or invalid key | Confirm the key is enabled for Gemini API in AI Studio; add another distinct key if available. |
| Weights are missing or incomplete | Click the relevant sidebar download button or repeat Step 7. |
| Inference is slow | Turn off multi-scale boost or disable one detector; CPU inference is slower than GPU. |
| Port 8501 is busy | Run `python -m streamlit run app.py --server.port 8502`. |
| Indic text appears as squares | Install/use an Indic-capable system font. |

### Setup summary for each model

| Model | Needs | Windows support | Checkpoint |
|---|---|---|---|
| YOLOv10x | PyTorch + Ultralytics | Yes | `md2_PT_indicdlp_FT.pt` |
| DocLayout-YOLO | PyTorch + DocLayout-YOLO package | Yes | `doclayout_yolo_indicdlp.pt` |

## 9. Limitations and future work

**Limitations**

- **Boxes only.** Output is rectangular bounding boxes, not polygons, so slanted or irregular regions are
  approximated.
- **Heuristic reading order.** The ordering sorts by position in bands. It can mis-order complex layouts such as
  multi-column pages with spanning headlines or wrapped figures.
- **No new training or benchmark.** Accuracy figures are the published ones for the IndicDLP checkpoints. The
  contribution of multi-scale and ensemble fusion has not been benchmarked on the full test set.
- **Hierarchical classes.** Distinguishing headline levels, list levels and question levels depends on subtle size
  cues and gives the lowest confidences in the qualitative examples.
- **Translations.** The 12-language labels are for display and need native-speaker review before formal use.
- **One page at a time.** There is no multi-page PDF handling.

**Future work**

- Quantitative evaluation of multi-scale and ensemble fusion on the IndicDLP test split, with per-class AP.
- Tuned per-model fusion weights instead of equal weighting.
- Multi-page PDF input and batch processing.
- A learned reading-order model and hand-off of detected regions to OCR for Indic scripts.
- Additional export formats (COCO JSON, PAGE-XML, HTML).

---

## 10. Project structure

| Path | What it is |
|---|---|
| `app.py` | The Streamlit app: animations, live reveal, multi-scale inference, ensemble fusion, localised results, exports |
| `i18n.py` | Names for all 42 classes in 12 languages |
| `requirements.txt` | Python dependencies for the app |
| `assets/` | The sample input and output images used in this README |
| `weights/` | Model checkpoints (downloaded separately, not in git) |
| `data/examples/`, `fig/images/` | Sample pages for the gallery |
| `doclayout-yolo/` | Model code needed to run DocLayout-YOLO |

---

## 11. References

### 11.1 Libraries

[Ultralytics YOLOv10](https://github.com/ultralytics/ultralytics),
[DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO),
[ensemble-boxes](https://github.com/ZFTurbo/Weighted-Boxes-Fusion), [Streamlit](https://streamlit.io) and PyTorch.

### 11.2 References

1. A. Wang, H. Chen, L. Liu, et al. *YOLOv10: Real-Time End-to-End Object Detection.* NeurIPS 2024.
2. Z. Zhao, H. Kang, B. Wang, C. He. *DocLayout-YOLO: Enhancing Document Layout Analysis through Diverse Synthetic
   Data and Global-to-Local Adaptive Perception.* arXiv:2410.12628, 2024.
3. Y. Chen, J. Zhang, K. Peng, et al. *RoDLA: Benchmarking the Robustness of Document Layout Analysis Models.*
   CVPR 2024.
4. R. Solovyev, W. Wang, T. Gabruseva. *Weighted Boxes Fusion: Ensembling boxes from different object detection
   models.* Image and Vision Computing, 2021.


