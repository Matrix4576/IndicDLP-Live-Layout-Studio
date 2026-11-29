# IndicDLP Live Layout Studio

An interactive workflow for digitising historical Bengali newspaper pages. The application detects page regions with YOLOv10x and DocLayout-YOLO, combines their bounding boxes with multi-scale inference and Weighted Boxes Fusion (WBF), and organises the results into five reader-oriented classes. Text regions can then be transcribed with Gemini OCR and exported for review and downstream use.

> **Project focus:** this work applies existing IndicDLP-trained detectors to historical Bengali newspapers. It is not a project about expanding or explaining IndicDLP's full multilingual label system.

## Problem and motivation

Given a scanned newspaper page, first identify its layout and draw bounding boxes around the regions that matter to a reader: **Headline, Subtitle, BodyText, Caption, and Image**. The detected text regions can then be cropped and transcribed in Bengali with OCR. Image regions are kept as visual context and are not sent through the OCR transcription step.

The goal is to support the **restoration and preservation of historical Indian newspapers**, and to make their contents easier to search and study. Recovering text and page structure from old Bengali newspapers can help researchers retrieve evidence about India's past and understand social and historical change through contemporary sources.

## Workflow

1. Load a scanned Bengali newspaper page (or a PDF batch).
2. Run YOLOv10x and DocLayout-YOLO on the page, using one or more inference scales.
3. Merge overlapping predictions with WBF to form an ensemble result.
4. Consolidate the detector's fine-grained IndicDLP labels into five broad classes and display bounding boxes over the page.
5. Crop text regions and submit them to Gemini for Bengali transcription; review or correct the returned text.
6. Export annotated pages, detections, transcriptions, and supported structured formats.

The detector checkpoints retain their IndicDLP label outputs internally. The five-class mapping is applied by the application for newspaper-oriented display and annotation.

## Why five broad classes?

IndicDLP's 42 labels describe many fine-grained elements, including folios, footers, footnotes, page numbers, tables of contents, and ordered or unordered list levels. Those distinctions can be useful for general document analysis, but are often more detailed than needed for human-oriented newspaper understanding. Readers usually navigate a page through its headline, supporting subtitle, body text, captions, and images.

Consolidating the detailed labels into these five components retains the main content hierarchy and visual context while reducing annotation complexity. It also makes annotation more consistent and practical for downstream NLP and document-understanding work. In this project, labels not assigned to a specific heading, caption, or image category fall into **BodyText**; advertisements are grouped with **Image**.

### IndicDLP-to-project label mapping

| IndicDLP labels | Project class |
|---|---|
| `headline` | **Headline** |
| `sub-headline`, `subsub-headline`, `chapter-title`, `section-title`, `sub-section-title`, `subsub-section-title` | **Subtitle** |
| `answer`, `author`, `contact-info`, `dateline`, `first-level-question`, `folio`, `footer`, `footnote`, `header`, `index`, `jumpline`, `options`, `ordered-list`, `page-number`, `paragraph`, `placeholder-text`, `quote`, `reference`, `second-level-question`, `sidebar`, `sub-ordered-list`, `subsub-ordered-list`, `sub-unordered-list`, `subsub-unordered-list`, `table-of-contents`, `third-level-question`, `unordered-list`, `website-link` | **BodyText** |
| `figure-caption`, `table-caption` | **Caption** |
| `figure`, `table`, `formula`, `flag`, `advertisement` | **Image** |

This table describes the project's broad grouping. The source label remains available in detection records for traceability.

## Background and related work

The project uses released IndicDLP-trained checkpoints rather than building new detectors from scratch. IndicDLP provides a broad layout-parsing dataset; its published dataset description reports 119,806 pages, 1,856,241 annotated regions, 42 labels, 11 Indic languages plus English, and 12 document domains. Here it serves as the source of the two newspaper layout detectors:

- **YOLOv10x** provides the first set of region boxes.
- **DocLayout-YOLO** provides a complementary set of region boxes using a document-specialised YOLO model.
- **Weighted Boxes Fusion** combines overlapping same-class predictions by confidence-weighting box coordinates, retaining regions found by either detector.

The project also uses multi-scale inference: running a detector at more than one image size can recover small or faint regions that a single pass misses. The resulting boxes are then grouped into the five project classes described above.

## Data and annotation

The project evaluation and annotation batch is **Batch 06**, consisting of 100 scanned pages of *Jugantar* from 11–26 March 1946. The Label Studio export used for the reported evaluation contains 9,621 regions across the five broad classes. The annotations began from ensemble proposals and were corrected by annotators, including moving boxes, adding missing boxes, and setting classes.

| Batch 06 class | Regions | Share |
|---|---:|---:|
| BodyText | 5,232 | 54.4% |
| Image | 1,547 | 16.1% |
| Subtitle | 1,530 | 15.9% |
| Headline | 1,251 | 13.0% |
| Caption | 61 | 0.6% |
| **Total** | **9,621** | **100%** |

## Evaluation results

### Published detector scores on IndicDLP

These are the reported IndicDLP benchmark mAP[50:95] scores for the pretrained checkpoints, not results newly measured on Batch 06.

| Checkpoint | Published mAP[50:95] |
|---|---:|
| YOLOv10x (UED-mini pretrained) | 57.7 |
| DocLayout-YOLO | 54.5 |
| YOLOv10x (without UED-mini pretraining) | 55.0 |

### Layout evaluation on held-out Batch 06 pages

The following scores compare predictions with the human-corrected labels on 50 held-out pages. They measure agreement with that reference, not fully independent accuracy: the annotation process started from the ensemble's proposals.

| Pipeline | mAP50 | mAP[50:95] |
|---|---:|---:|
| YOLOv10x, single scale | 88.5 | 84.1 |
| YOLOv10x, multi-scale | 93.0 | 89.8 |
| DocLayout-YOLO, single scale | 88.9 | 85.0 |
| DocLayout-YOLO, multi-scale | 92.9 | 90.3 |
| Ensemble fusion, equal weights | **99.5** | **97.9** |

### Page-level detector benchmark

Mean values over all 100 Batch 06 pages:

| Pipeline | Regions/page | Classes/page | Mean confidence | Single-pass GPU time/page | Multi-scale GPU time/page |
|---|---:|---:|---:|---:|---:|
| YOLOv10x | 79.7 | 10.4 | 0.680 | 79 ms | 195 ms |
| DocLayout-YOLO | 82.2 | 10.0 | 0.679 | 70 ms | 169 ms |
| Ensemble fusion | **101.9** | **12.1** | 0.670 | — | 369 ms |

The ensemble returned 10,193 regions across the 100 pages, compared with 7,966 for YOLOv10x and 8,222 for DocLayout-YOLO. At IoU ≥ 0.5, 86.3% of YOLOv10x boxes were matched by DocLayout-YOLO, and 83.7% of DocLayout-YOLO boxes were matched by YOLOv10x. The ensemble retained 99.2% and 99.4% of the respective models' boxes.

### Bengali transcription corpus

The Batch 06 text reference contains 8,074 transcribed text regions; image regions were intentionally excluded. It contains 1,542,581 characters, averaging 191 characters per region, and 99.7% of the letters are Bengali. The transcriptions were human-checked, but Gemini helped create the first draft, so this is not an independent ground truth for scoring Gemini.

### Interpreting the numbers

- Batch 06 is one newspaper from one period. Results may not transfer to other newspapers, dates, or scan conditions.
- The held-out mAP reference is partly circular because it was created by correcting ensemble-generated proposals. The high ensemble score should therefore be read as agreement with that reference, not proof of independent superiority.
- The detector-only GPU benchmark is distinct from the longer OCR workflow, which makes external Gemini API calls.
- OCR and English translation quality have not been scored against an independent human reference.

## Asynchronous Gemini OCR

The application sends region crops to Gemini asynchronously, so independent text regions can be processed while other requests are in flight instead of waiting for each request to finish in sequence. Requests rotate across up to seven configured Gemini API keys for pacing and failover. The current scheduler caps simultaneous requests at **three** to respect API limits. In the observed newspaper-page workflow, asynchronous processing reduced the end-to-end OCR time from roughly **10–15 minutes to a little over four minutes**; actual time depends on the number of text regions, API latency, and quota waits.

This timing is for the OCR workflow, not the detector inference benchmark above. The detector ensemble itself averages 369 ms per page on the reported GPU benchmark.

## Application outputs

- Interactive page view with colour-coded boxes and five broad class names.
- Annotated image and structured detection data, including boxes, confidence, project label, and source detector label.
- Bengali Gemini transcription for text-bearing regions, with review/editing support.
- Batch and document exports supported by the application, including JSON, COCO JSON, PAGE-XML, HTML, and reading-order text.

## Run the application

### Requirements

- Python 3.10 or newer
- Git
- Internet access for package/model downloads and Gemini OCR
- NVIDIA GPU recommended for faster detection; CPU inference is supported
- A Gemini API key is required for transcription, but not for layout detection

### Setup

```powershell
git clone <repository-url>
cd IndicDLP-Live-Layout-Studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

For CPU-only setup, install PyTorch with `pip install torch torchvision`. For another CUDA version, use the selector at <https://pytorch.org/get-started/locally/>.

Create a `.env` file in the project root and add one or more Gemini keys using the numbered names supported by the application, for example:

```dotenv
GOOGLE_GEMINI_API_KEY_ONE=your_key_here
GOOGLE_GEMINI_API_KEY_TWO=your_second_key_here
```

Keep API keys private; do not commit `.env`. Model checkpoints are stored in `weights/` and can be downloaded from the application when prompted, or placed there manually using the links shown in the app.

### Launch

```powershell
python -m streamlit run app.py
```

Open <http://localhost:8501>, upload a Bengali newspaper page or PDF, run layout detection, then request OCR for the detected text regions. Batch OCR processes outstanding text crops asynchronously and reports completion or failed regions.

## Repository map

| Path | Purpose |
|---|---|
| `app.py` | Streamlit interface, layout detection, fusion, OCR, and exports |
| `gemini_scheduler.py` | Shared Gemini request pacing, asynchronous scheduling, and retry handling |
| `i18n.py` | Display translations for detector labels |
| `weights/` | Downloaded model checkpoints (not stored in Git) |
| `data/examples/`, `assets/`, `fig/images/` | Example scans and demo outputs |
| `requirements.txt` | Python dependencies |

## References

- Nath, O., Kukkala, S., Khapra, M., & Sarvadevabhatla, R. K. *IndicDLP: A Foundational Dataset for Multi-Lingual and Multi-Domain Document Layout Parsing.* [arXiv:2512.20236](https://arxiv.org/abs/2512.20236); [project page](https://indicdlp.github.io/).
- Wang, A. et al. *YOLOv10: Real-Time End-to-End Object Detection.* NeurIPS 2024.
- Zhao, Z. et al. *DocLayout-YOLO: Enhancing Document Layout Analysis through Diverse Synthetic Data and Global-to-Local Adaptive Perception.* 2024.
- Solovyev, R., Wang, W., & Gabruseva, T. *Weighted Boxes Fusion: Ensembling boxes from different object detection models.* Image and Vision Computing, 2021.
