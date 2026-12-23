import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";

const auth = vi.hoisted(() => ({
  firebaseConfigured: true,
  observeAuthState: vi.fn(),
  registerWithEmail: vi.fn(),
  signInWithEmail: vi.fn(),
  signOutCurrentUser: vi.fn(),
}));

vi.mock("../lib/firebase.js", () => auth);

import AuthGate from "./AuthGate.jsx";

beforeEach(() => {
  auth.observeAuthState.mockImplementation((callback) => {
    callback(null);
    return vi.fn();
  });
  auth.signInWithEmail.mockResolvedValue({});
  auth.registerWithEmail.mockResolvedValue({});
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("Firebase authentication gate", () => {
  it("renders sign-in and registration controls", () => {
    render(
      <AuthGate>
        <div>Private workspace</div>
      </AuthGate>,
    );

    expect(screen.getByRole("heading", { name: "Welcome back" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "New to DocuMind? Create an account" }));
    expect(screen.getByRole("heading", { name: "Create your account" })).toBeTruthy();
  });

  it("submits email and password sign-in", async () => {
    render(
      <AuthGate>
        <div>Private workspace</div>
      </AuthGate>,
    );

    fireEvent.change(screen.getByLabelText("Email"), {
      target: { value: "owner@example.com" },
    });
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "secret123" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));

    await waitFor(() => {
      expect(auth.signInWithEmail).toHaveBeenCalledWith(
        "owner@example.com",
        "secret123",
      );
    });
  });

  it("shows signed-in application content", () => {
    auth.observeAuthState.mockImplementation((callback) => {
      callback({ uid: "firebase-user-a" });
      return vi.fn();
    });

    render(
      <AuthGate>
        <div>Private workspace</div>
      </AuthGate>,
    );

    expect(screen.getByText("Private workspace")).toBeTruthy();
  });
});
