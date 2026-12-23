# Documind ai
AI-powered document question-answering and summarisation platform.

## Deployment guide

This guide prepares deployment to Firebase Hosting, Render, and Supabase.
It does not perform a deployment or apply resources.

### 1. Firebase Authentication

1. Open Firebase Console → Authentication → Sign-in method.
2. Enable Email/Password.
3. Add `localhost` and `127.0.0.1` to authorized domains for local testing.
4. Add `documinda1.web.app` and `documinda1.firebaseapp.com` if needed.
5. Create or identify the Firebase web app and collect:
   - `apiKey`
   - `authDomain`
   - `projectId`
   - `appId`

These frontend values are public Firebase configuration, not secrets.

### 2. Supabase project

1. Create or select a Supabase project.
2. Obtain the PostgreSQL connection URI from Supabase Database settings.
3. It must use TLS and include `sslmode=require` or stricter.
4. Store the URI only in Render as `DATABASE_URL`.

### 3. Apply the PostgreSQL migration

Apply `backend/migrations/001_initial_schema.sql` once in the Supabase SQL
Editor, or with an approved database migration process. This migration creates
pgvector, 384-dimensional embeddings, profiles, documents, chunks,
conversations, and messages. Review it before applying and do not run it against
the live database without approval.

### 4. Create private Storage

In Supabase Storage:

1. Create a private bucket named `documind-private-documents`, or intentionally
   choose another name and set `SUPABASE_STORAGE_BUCKET` to the same value.
2. Do not make the bucket public.
3. The backend uses owner-prefixed storage paths and signed-in-user scoping.

### 5. Render environment

Configure these Render environment variables in the backend service:

Backend secrets:

- `DATABASE_URL`
- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`
- `GEMINI_API_KEY`
- `FIREBASE_PROJECT_ID`
- `FIREBASE_SERVICE_ACCOUNT_JSON` or approved Google application credentials

Application settings:

- `SUPABASE_STORAGE_BUCKET=documind-private-documents`
- `GEMINI_MODEL=gemini-3.5-flash-lite`
- `CORS_ORIGINS=https://documinda1.web.app,https://documinda1.firebaseapp.com,http://localhost:5173,http://127.0.0.1:5173`
- `DATABASE_POOL_MIN_SIZE=1`
- `DATABASE_POOL_MAX_SIZE=2`
- `DATABASE_POOL_TIMEOUT_SECONDS=10`
- `MAX_UPLOAD_SIZE_MB=10`

Never put `SUPABASE_SERVICE_ROLE_KEY`, `FIREBASE_SERVICE_ACCOUNT_JSON`, database
credentials, or private keys in frontend variables or source files.

### 6. Deploy the backend

Do not deploy until the migration and private bucket exist. Render can use
`render.yaml`:

```text
Build: pip install --upgrade pip && pip install -r requirements.txt
Start: uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1
Health check: /health/ready
```

`/health` is liveness-only. `/health/ready` returns 503 until the database,
Supabase Storage settings, Gemini key, and Firebase Admin configuration are
ready.

### 7. Configure the frontend API

Set the production frontend environment value to the Render HTTPS service URL:

```text
VITE_API_BASE_URL=https://<your-render-service>.onrender.com
VITE_FIREBASE_API_KEY=<public Firebase apiKey>
VITE_FIREBASE_AUTH_DOMAIN=<public Firebase authDomain>
VITE_FIREBASE_PROJECT_ID=<public Firebase projectId>
VITE_FIREBASE_APP_ID=<public Firebase appId>
```

Set these values in the build environment or in an approved local
`frontend/.env.production` file. Do not add backend secrets to this file.

### 8. Build and deploy the frontend

After the Render backend is available and the production environment values are
set:

```powershell
cd frontend
npm install
npm run build
cd ..
firebase deploy --only hosting
```

`firebase.json` publishes `frontend/dist`, so the build and deploy commands must
run in that order. Do not deploy before explicit approval.

### 9. Post-deployment verification

1. Register a test account and confirm sign-in persists after refresh.
2. Sign out and confirm the application is inaccessible until signing in again.
3. Upload PDF, DOCX, and TXT documents.
4. Confirm only the signed-in user's documents are listed.
5. Ask document-specific questions and verify page citations.
6. Generate a summary.
7. Preview and download originals.
8. Delete a document and confirm metadata, chunks, storage object, and
   conversation records are removed.
9. Sign in as a second account and confirm the first account's files and
   conversation IDs are inaccessible.

Live verification has not occurred until real Supabase, Render, and Firebase
credentials are configured and an approved deployment is performed.
