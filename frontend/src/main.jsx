import React from "react";
import { createRoot } from "react-dom/client";

import App from "./App.jsx";
import AuthGate from "./components/AuthGate.jsx";
import { getCurrentIdToken } from "./lib/firebase.js";
import { setApiIdTokenProvider } from "./lib/api.js";
import "./styles.css";

setApiIdTokenProvider(getCurrentIdToken);

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <AuthGate>
      <App />
    </AuthGate>
  </React.StrictMode>,
);
