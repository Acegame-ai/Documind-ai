import { useCallback, useEffect, useRef, useState } from "react";

import Composer from "./components/Composer.jsx";
import Conversation from "./components/Conversation.jsx";
import DocumentPreviewDialog from "./components/DocumentPreviewDialog.jsx";
import Icon from "./components/Icon.jsx";
import SettingsDialog from "./components/SettingsDialog.jsx";
import Sidebar from "./components/Sidebar.jsx";
import UploadDialog from "./components/UploadDialog.jsx";
import SummaryDialog from "./components/SummaryDialog.jsx";
import { signOutCurrentUser } from "./lib/firebase.js";
import {
  API_BASE_URL,
  askQuestion,
  appendConversationMessage,
  deleteDocument,
  getDocumentConversation,
  getHealth,
  listDocuments,
} from "./lib/api.js";

function createMessageId() {
  return globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`;
}

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [documentState, setDocumentState] = useState({
    loading: true,
    error: "",
  });
  const [backendStatus, setBackendStatus] = useState("checking");
  const [conversations, setConversations] = useState({});
  const [conversationLoadingFilename, setConversationLoadingFilename] =
    useState("");
  const [selectedFilename, setSelectedFilename] = useState(() => {
    try {
      return localStorage.getItem("documind-active-document") || null;
    } catch {
      return null;
    }
  });
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("documind-theme") === "dark" ? "dark" : "light";
    } catch {
      return "light";
    }
  });
  const [isAsking, setIsAsking] = useState(false);
  const [deletingFilename, setDeletingFilename] = useState("");
  const [globalError, setGlobalError] = useState("");
  const [notice, setNotice] = useState("");
  const [uploadOpen, setUploadOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [previewFilename, setPreviewFilename] = useState(null);
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);
  const [summaryFilename, setSummaryFilename] = useState(null);
  const conversationLoads = useRef(new Map());

  const loadConversation = useCallback(async (filename) => {
    if (conversationLoads.current.has(filename)) {
      return conversationLoads.current.get(filename);
    }
    setConversationLoadingFilename(filename);
    const request = getDocumentConversation(filename)
      .then((conversation) => {
        setConversations((current) => ({
          ...current,
          [filename]: conversation,
        }));
        return conversation;
      })
      .catch((error) => {
        setGlobalError(error.message);
        return null;
      })
      .finally(() => {
        conversationLoads.current.delete(filename);
        setConversationLoadingFilename((current) =>
          current === filename ? "" : current,
        );
      });
    conversationLoads.current.set(filename, request);
    return request;
  }, []);

  const refreshDocuments = useCallback(async () => {
    setDocumentState({ loading: true, error: "" });
    try {
      const result = await listDocuments();
      const nextDocuments = result.documents || [];
      setDocuments(nextDocuments);
      setDocumentState({ loading: false, error: "" });
      setSelectedFilename((current) => {
        const nextFilename =
          current && nextDocuments.some((document) => document.filename === current)
            ? current
            : null;
        return nextFilename;
      });
    } catch (error) {
      setDocumentState({ loading: false, error: error.message });
    }
  }, []);

  const checkBackend = useCallback(async () => {
    setBackendStatus("checking");
    try {
      const result = await getHealth();
      setBackendStatus(result?.status === "ok" ? "online" : "offline");
    } catch {
      setBackendStatus("offline");
    }
  }, []);

  useEffect(() => {
    refreshDocuments();
    checkBackend();
  }, [refreshDocuments, checkBackend]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("documind-theme", theme);
    } catch {
      setGlobalError("The theme preference could not be saved.");
    }
  }, [theme]);

  useEffect(() => {
    try {
      if (selectedFilename) {
        localStorage.setItem("documind-active-document", selectedFilename);
      } else {
        localStorage.removeItem("documind-active-document");
      }
    } catch {
      setGlobalError("The selected document could not be remembered.");
    }
  }, [selectedFilename]);

  useEffect(() => {
    if (
      selectedFilename &&
      documents.some((document) => document.filename === selectedFilename) &&
      !conversations[selectedFilename]
    ) {
      loadConversation(selectedFilename);
    }
  }, [selectedFilename, documents, conversations, loadConversation]);

  const messages = selectedFilename
    ? conversations[selectedFilename]?.messages || []
    : [];

  async function handleQuestion(question) {
    if (isAsking || !selectedFilename) return;
    const filename = selectedFilename;
    const conversation = conversations[filename];
    if (!conversation?.conversation_id) {
      setGlobalError("The document conversation is still loading. Try again.");
      return;
    }
    const userId = createMessageId();
    const assistantId = createMessageId();
    setGlobalError("");
    setConversations((current) => ({
      ...current,
      [filename]: {
        ...current[filename],
        messages: [
          ...current[filename].messages,
          { id: userId, role: "user", text: question },
          { id: assistantId, role: "assistant", loading: true },
        ],
      },
    }));
    setIsAsking(true);

    try {
      let savedUserMessage;
      try {
        savedUserMessage = await appendConversationMessage(
          conversation.conversation_id,
          { role: "user", text: question },
        );
      } catch (error) {
        setConversations((current) => ({
          ...current,
          [filename]: {
            ...current[filename],
            messages: current[filename].messages.map((message) =>
              message.id === assistantId
                ? { ...message, loading: false, error: error.message }
                : message,
            ),
          },
        }));
        setGlobalError(error.message);
        return;
      }
      setConversations((current) => ({
        ...current,
        [filename]: {
          ...current[filename],
          messages: current[filename].messages.map((message) =>
            message.id === userId
              ? { ...message, id: savedUserMessage.id }
              : message,
          ),
        },
      }));

      let rawResponse;
      try {
        rawResponse = await askQuestion(question, filename);
      } catch (error) {
        setConversations((current) => ({
          ...current,
          [filename]: {
            ...current[filename],
            messages: current[filename].messages.map((message) =>
              message.id === assistantId
                ? { ...message, loading: false, error: error.message }
                : message,
            ),
          },
        }));
        try {
          await appendConversationMessage(conversation.conversation_id, {
            role: "assistant",
            text: error.message,
            error: error.message,
          });
        } catch (saveError) {
          setGlobalError(saveError.message);
        }
        return;
      }
      const response = {
        ...rawResponse,
        sources: rawResponse.sources.filter(
          (source) => source.filename === filename,
        ),
        passages: rawResponse.passages.filter(
          (passage) => passage.filename === filename,
        ),
      };
      const assistantMessage = {
        role: "assistant",
        text: response.answer,
        response: {
          answer: response.answer,
          sources: response.sources,
        },
      };
      setConversations((current) => ({
        ...current,
        [filename]: {
          ...current[filename],
          messages: current[filename].messages.map((message) =>
            message.id === assistantId
              ? { ...message, ...assistantMessage, response, loading: false }
              : message,
          ),
        },
      }));
      try {
        const savedAssistantMessage = await appendConversationMessage(
          conversation.conversation_id,
          assistantMessage,
        );
        setConversations((current) => ({
          ...current,
          [filename]: {
            ...current[filename],
            messages: current[filename].messages.map((message) =>
              message.id === assistantId
                ? { ...message, id: savedAssistantMessage.id }
                : message,
            ),
          },
        }));
      } catch (error) {
        setGlobalError(
          `${error.message} This answer may not appear after a refresh.`,
        );
      }
    } finally {
      setIsAsking(false);
    }
  }

  function startNewChat() {
    setGlobalError("");
    setSelectedFilename(null);
    try {
      localStorage.removeItem("documind-active-document");
    } catch {
      setGlobalError("The selected document could not be cleared.");
    }
    setIsSidebarOpen(false);
  }

  async function handleUploadComplete(result) {
    setGlobalError("");
    await refreshDocuments();
    setSelectedFilename(result.filename);
    const conversation = await loadConversation(result.filename);
    setNotice(
      conversation?.messages?.length
        ? `${result.filename} is ready. Its conversation is open.`
        : `${result.filename} is ready. Start a new conversation.`,
    );
    setIsSidebarOpen(false);
  }

  async function handleDeleteDocument(filename) {
    const confirmed = globalThis.confirm(
      `Delete ${filename} and its indexed passages?`,
    );
    if (!confirmed) return;

    setDeletingFilename(filename);
    setGlobalError("");
    try {
      await deleteDocument(filename);
      setConversations((current) => {
        const next = { ...current };
        delete next[filename];
        return next;
      });
      if (selectedFilename === filename) {
        setSelectedFilename(null);
      }
      await refreshDocuments();
      setNotice(`${filename} was deleted.`);
    } catch (error) {
      setGlobalError(error.message);
    } finally {
      setDeletingFilename("");
    }
  }

  function selectDocument(filename) {
    setSelectedFilename(filename);
    setGlobalError("");
    if (filename && !conversations[filename]) loadConversation(filename);
    setIsSidebarOpen(false);
  }

  return (
    <div className="app-shell">
      <Sidebar
        documents={documents}
        documentState={documentState}
        selectedFilename={selectedFilename}
        onSelectDocument={selectDocument}
        onOpenPreview={(filename) => {
          setPreviewFilename(filename);
          setIsSidebarOpen(false);
        }}
        onNewChat={startNewChat}
        onOpenUpload={() => setUploadOpen(true)}
        onOpenSettings={() => setSettingsOpen(true)}
        onDeleteDocument={handleDeleteDocument}
        deletingFilename={deletingFilename}
        backendStatus={backendStatus}
        isOpen={isSidebarOpen}
        onClose={() => setIsSidebarOpen(false)}
        onRetryDocuments={refreshDocuments}
        onSummariseDocument={setSummaryFilename}
        theme={theme}
        onToggleTheme={() =>
          setTheme((current) => (current === "dark" ? "light" : "dark"))
        }
        onSignOut={async () => {
          try {
            await signOutCurrentUser();
          } catch (error) {
            setGlobalError(error.message || "Could not sign out.");
          }
        }}
      />

      <main className="workspace">
        <header className="workspace-header">
          <div className="header-title-group">
            <button
              className="icon-button mobile-menu"
              type="button"
              aria-label="Open navigation"
              onClick={() => setIsSidebarOpen(true)}
            >
              <Icon name="menu" />
            </button>
            <div className="active-document-heading">
              <span className="header-title">
                {selectedFilename || "Document assistant"}
              </span>
              <span className="header-subtitle">
                {selectedFilename
                  ? "Answers use only this document"
                  : "Choose a document to start a private conversation"}
              </span>
            </div>
          </div>
          <div className="header-actions">
            <button
              className="header-upload-button"
              type="button"
              onClick={() => setUploadOpen(true)}
            >
              <Icon name="add" size={16} />
              <span>Add document</span>
            </button>
          </div>
        </header>

        <section className="workspace-body">
          {(globalError || notice) && (
            <div
              className={`app-notice${globalError ? " is-error" : ""}`}
              role={globalError ? "alert" : "status"}
            >
              <span>{globalError || notice}</span>
              <button
                className="icon-button"
                type="button"
                aria-label="Dismiss message"
                onClick={() => {
                  setGlobalError("");
                  setNotice("");
                }}
              >
                <Icon name="close" size={15} />
              </button>
            </div>
          )}
          {backendStatus === "offline" && (
            <div className="connection-banner" role="status">
              <span>
                The backend is unavailable. Check that the API is running, then
                retry.
              </span>
              <button type="button" onClick={checkBackend}>
                Retry connection
              </button>
            </div>
          )}

          <Conversation
            messages={messages}
            documents={documents}
            selectedFilename={selectedFilename}
            isLoading={conversationLoadingFilename === selectedFilename}
            onSuggested={handleQuestion}
            onUpload={() => setUploadOpen(true)}
            onSelectDocument={selectDocument}
          />
          <Composer
            onSubmit={handleQuestion}
            disabled={
              isAsking ||
              !selectedFilename ||
              conversationLoadingFilename === selectedFilename
            }
            selectedFilename={selectedFilename}
          />
        </section>
      </main>

      {uploadOpen && (
        <UploadDialog
          onClose={() => setUploadOpen(false)}
          onUploaded={handleUploadComplete}
        />
      )}
      {settingsOpen && (
        <SettingsDialog
          onClose={() => setSettingsOpen(false)}
          apiBaseUrl={API_BASE_URL}
          backendStatus={backendStatus}
          onCheckConnection={checkBackend}
          isChecking={backendStatus === "checking"}
        />
      )}
      {previewFilename && (
        <DocumentPreviewDialog
          filename={previewFilename}
          documents={documents}
          onNavigate={setPreviewFilename}
          onClose={() => setPreviewFilename(null)}
        />
      )}
      {summaryFilename && (
        <SummaryDialog
          filename={summaryFilename}
          onClose={() => setSummaryFilename(null)}
        />
      )}
    </div>
  );
}
