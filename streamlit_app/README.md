# SIGNOVA Streamlit experience

Seven-page presentation and recognition frontend for the full SIGNOVA repository. It surfaces research across multiple sign-language datasets while preserving each system's language, task, input format and evaluation caveats.

## Requirements

Use Python 3.12, matching the repository's project runtime. Create a frontend environment so model-specific packages remain isolated:

```powershell
python -m venv .venv-signova-ui
.\.venv-signova-ui\Scripts\Activate.ps1
python -m pip install -r streamlit_app\requirements.txt
```

The frontend pins Streamlit 1.68.0 because the visual design targets Streamlit DOM hooks, and installs its Arrow-compatible NumPy version. Keep MediaPipe/ONNX model dependencies in their documented worker environment; do not combine incompatible ML locks in the UI environment.

For the Isharah inference worker, use a separate environment:

```powershell
python -m venv .venv-isharah
.\.venv-isharah\Scripts\Activate.ps1
python -m pip install -r isharah500\sli_recognition\requirements.txt
deactivate
```

The app discovers `.venv-isharah` automatically. To use another compatible interpreter, set `$env:SIGNOVA_ISHARAH_PYTHON` to its full `python.exe` path before launch.

## Launch

From the repository root:

```powershell
.\.venv-signova-ui\Scripts\Activate.ps1
Set-Location streamlit_app
$env:PYTHONPATH = (Resolve-Path ..).Path
streamlit run app.py --server.port 8765
```

Open `http://localhost:8765`.

The app includes Home, Recognition Studio, Model Hub, Dataset Explorer, Technology, Research & Evaluation, and About SIGNOVA. Only ready inference adapters become selectable. Isharah-500 uses the project `.venv` as an isolated inference worker by default; set `SIGNOVA_ISHARAH_PYTHON` to another compatible Python path if needed. Its subprocess boundary keeps MediaPipe/ONNX dependencies out of the Streamlit environment. The Isharah assets are checked locally and are ignored by Git in this workspace. Prepare them with the pinned project downloader only when needed and when the model license permits:

```powershell
python -m isharah500.sli_recognition.download_model
```

Run that command from the repository root in an environment with the documented Isharah dependencies and network access. A clean clone may need these model assets.

## Notes

- Uploads are saved only to a temporary file while inference runs, then removed.
- History is limited to the current Streamlit session.
- Arabic navigation, page headings, primary studio controls and recognition results are localized; Arabic output uses RTL styling. Research narratives remain in English.
- Evaluation metrics are explicitly scoped to each report and test subset.
- Dataset media, model weights, training scripts and root CI dependencies are not changed by the frontend.

See [PROJECT_INVENTORY.md](PROJECT_INVENTORY.md) for model and dataset status.
