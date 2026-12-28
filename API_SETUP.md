# PlantVillage API connection and testing

The checked-in frontend is the Streamlit app in `frontend/app.py`; this workspace
does not contain a Vite/JavaScript website. The Streamlit app reads
`PLANTVILLAGE_API_BASE_URL` (or `VITE_API_BASE_URL` as a compatibility alias)
from its process environment. Set the value to the FastAPI base URL only; the
app adds `/predict`, `/history`, and `/analytics`.

## Local test on Windows

Open two PowerShell terminals at the project root.

In the backend terminal:

```powershell
$env:CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000,http://localhost:8501,http://127.0.0.1:8501"
uvicorn backend.main:app --reload
```

In the frontend terminal:

```powershell
$env:PLANTVILLAGE_API_BASE_URL = "http://127.0.0.1:8000"
streamlit run frontend/app.py
```

Confirm the API is healthy at `http://127.0.0.1:8000/` and its interactive API
documentation is at `http://127.0.0.1:8000/docs`. Upload a real `.jpg`, `.jpeg`,
or `.png` leaf image, then select **Predict Disease**. The app uploads it as
multipart field `file`, matching the FastAPI `UploadFile` parameter, and shows
the API's `predicted_class` and `confidence` values. The History and Analytics
tabs read `/history` and `/analytics` respectively.

## Production or a separate Vite website

Set `PLANTVILLAGE_API_BASE_URL` in the deployed Streamlit service to the public
FastAPI base URL, for example `https://api.example.com`. Public backend URLs
must use HTTPS; HTTP is accepted only for loopback addresses during local
testing. For a Vite frontend hosted separately, set `VITE_API_BASE_URL` in that
frontend's environment to the same HTTPS base URL (do not append `/predict`),
then rebuild/restart its frontend. The Vite frontend source is not present in
this workspace, so its build-time environment configuration cannot be edited
here.

Set `CORS_ORIGINS` in the backend deployment to a comma-separated list of the
exact frontend origins, including scheme and port where applicable, for example
`https://plants.example.com`. Restart the backend after changing it. The API
allows the common local development origins by default; production origins
should be explicitly configured rather than allowing every website.
