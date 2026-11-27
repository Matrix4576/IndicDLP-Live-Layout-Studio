# Setup

## 1. Get the project

```bash
git clone https://github.com/Matrix4576/IndicDLP-Live-Layout-Studio.git
cd IndicDLP-Live-Layout-Studio
```

Install Python 3.10+ and Git first.

## 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install packages

Install PyTorch, then the project requirements:

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -r requirements.txt
```

For an NVIDIA GPU, use the matching CUDA command from [PyTorch](https://pytorch.org/get-started/locally/) instead of the standard PyTorch install.

## 4. Add Gemini API key(s)

Copy `.env.example` to `.env` and add at least one Google AI Studio key. Add more keys in the remaining slots if available; up to seven are supported. Keep `.env` private and do not commit it.

```powershell
# Windows PowerShell
Copy-Item .env.example .env
notepad .env
```

```bash
# macOS
cp .env.example .env
open -e .env
```

## 5. Run

```bash
python -m streamlit run app.py
```

Open <http://localhost:8501>. Download missing layout model weights with the buttons in the app sidebar. Gemini OCR defaults to **Gemini 3.1 Flash-Lite**; choose **Gemini 3.8 Flash** in the sidebar to switch.
