# Frontend

React + TypeScript + Vite web app (Tailwind CSS, shadcn/ui).

```
npm install
npm run dev        # http://localhost:5173, proxies /api -> backend (prefix stripped, WebSocket included)
npm run build      # typecheck + production build into dist/
npm run lint
npm run typecheck
```

The dev proxy targets `http://localhost:8000`; override with `VITE_BACKEND_URL` (read only by `vite.config.ts`).
The app always calls the relative base `/api`. In Docker, nginx must provide the same mapping.
Start the backend (`uvicorn` on port 8000) before using Upload / Start analyzing.
