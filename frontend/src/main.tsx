import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles/globals.css";

async function bootstrap() {
  // Checked inline (not via lib/env's IS_MOCK) so Vite replaces it with a literal and production
  // builds drop the dynamic import — and with it the whole MSW chunk and mock database.
  if (import.meta.env.VITE_API_MOCK === "true") {
    const { startMockWorker } = await import("./mocks/browser");
    await startMockWorker();
  }
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}

void bootstrap();
