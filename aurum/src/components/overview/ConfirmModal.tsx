interface ConfirmModalProps {
  open: boolean;
  title: string;
  description: string;
  warning?: string | null;
  confirmLabel: string;
  danger?: boolean;
  busy?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

export function ConfirmModal({
  open,
  title,
  description,
  warning,
  confirmLabel,
  danger = false,
  busy = false,
  onConfirm,
  onCancel,
}: ConfirmModalProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 px-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="confirm-modal-title"
    >
      <div className="w-full max-w-md rounded-2xl bg-surface p-6 space-y-4 shadow-2xl">
        <h2 id="confirm-modal-title" className="text-heading font-semibold text-ink">
          {title}
        </h2>
        <p className="text-body text-muted leading-relaxed">{description}</p>
        {warning ? (
          <div className="rounded-xl bg-warning/15 px-4 py-3 text-caption text-warning">
            {warning}
          </div>
        ) : null}
        <div className="flex items-center justify-end gap-3 pt-2">
          <button
            type="button"
            disabled={busy}
            onClick={onCancel}
            className="rounded-xl bg-elevated px-4 py-2.5 text-body font-medium text-ink hover:bg-white/10 transition cursor-pointer disabled:opacity-50"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={onConfirm}
            className={`rounded-xl px-4 py-2.5 text-body font-semibold transition cursor-pointer disabled:opacity-50 ${
              danger
                ? "bg-bearish text-ink hover:bg-bearish/90"
                : "bg-gold text-canvas hover:bg-gold/90"
            }`}
          >
            {busy ? "Working…" : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
