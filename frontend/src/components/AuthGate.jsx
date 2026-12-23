import { useEffect, useState } from "react";

import {
  firebaseConfigured,
  observeAuthState,
  registerWithEmail,
  signInWithEmail,
} from "../lib/firebase.js";
import Icon from "./Icon.jsx";

function authErrorMessage(error) {
  switch (error?.code) {
    case "auth/email-already-in-use":
      return "An account already exists for this email.";
    case "auth/invalid-credential":
    case "auth/wrong-password":
    case "auth/user-not-found":
      return "Email or password is incorrect.";
    case "auth/weak-password":
      return "Use a password with at least 6 characters.";
    case "auth/too-many-requests":
      return "Too many attempts. Wait a moment and try again.";
    default:
      return error?.message || "Authentication could not be completed.";
  }
}

export default function AuthGate({ children }) {
  const [user, setUser] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [mode, setMode] = useState("sign-in");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => observeAuthState((nextUser) => {
    setUser(nextUser);
    setIsLoading(false);
  }), []);

  if (!firebaseConfigured) {
    if (import.meta.env.PROD) {
      return (
        <main className="auth-shell">
          <section className="auth-panel" role="alert">
            <strong>Authentication unavailable</strong>
            <p>Firebase is not configured for this deployment.</p>
          </section>
        </main>
      );
    }
    return children;
  }

  if (isLoading) {
    return (
      <main className="auth-shell">
        <section className="auth-panel auth-loading" role="status">
          <span className="mini-spinner" />
          <p>Restoring your session…</p>
        </section>
      </main>
    );
  }
  if (user) return children;

  async function submit(event) {
    event.preventDefault();
    setError("");
    setSubmitting(true);
    try {
      if (mode === "register") {
        await registerWithEmail(email, password);
      } else {
        await signInWithEmail(email, password);
      }
    } catch (submitError) {
      setError(authErrorMessage(submitError));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="auth-shell">
      <section className="auth-panel" aria-labelledby="auth-title">
        <div className="auth-brand">
          <span className="auth-mark" aria-hidden="true">
            <Icon name="file" size={20} />
          </span>
          <div>
            <strong>DocuMind</strong>
            <span>Private document workspace</span>
          </div>
        </div>
        <div className="auth-copy">
          <h1 id="auth-title">
            {mode === "register" ? "Create your account" : "Welcome back"}
          </h1>
          <p>
            {mode === "register"
              ? "Start a private library for your documents."
              : "Sign in to open your document library."}
          </p>
        </div>
        <form className="auth-form" onSubmit={submit}>
          <label>
            <span>Email</span>
            <input
              type="email"
              autoComplete="email"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              required
            />
          </label>
          <label>
            <span>Password</span>
            <input
              type="password"
              autoComplete={mode === "register" ? "new-password" : "current-password"}
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              minLength={6}
              required
            />
          </label>
          {error && <p className="auth-error" role="alert">{error}</p>}
          <button className="auth-submit" type="submit" disabled={submitting}>
            {submitting
              ? "Please wait…"
              : mode === "register"
                ? "Create account"
                : "Sign in"}
          </button>
        </form>
        <button
          className="auth-switch"
          type="button"
          onClick={() => {
            setMode((current) => current === "sign-in" ? "register" : "sign-in");
            setError("");
          }}
        >
          {mode === "register"
            ? "Already have an account? Sign in"
            : "New to DocuMind? Create an account"}
        </button>
      </section>
    </main>
  );
}
