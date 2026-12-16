import type {
  DataStatus,
  DatabaseHealthStatus,
  SelfTestStatus,
} from "../../shared/contracts.ts";

const DATA_STATUS_STYLES: Record<DataStatus, string> = {
  LIVE: "bg-[#00C087]/15 text-[#00C087] border-[#00C087]/40",
  DELAYED: "bg-[#D4AF37]/15 text-[#D4AF37] border-[#D4AF37]/40",
  STALE: "bg-[#D4AF37]/15 text-[#D4AF37] border-[#D4AF37]/40",
  MARKET_CLOSED: "bg-[#A0A7B4]/10 text-[#A0A7B4] border-[#A0A7B4]/30",
  UNAVAILABLE: "bg-[#F6465D]/15 text-[#F6465D] border-[#F6465D]/40",
  NOT_CONFIGURED: "bg-[#252E3F]/60 text-[#A0A7B4] border-[#334057]",
};

export function DataStatusPill({ status }: { status: DataStatus }) {
  return (
    <span
      className={`inline-flex items-center px-2.5 py-1 rounded text-[11px] font-mono font-medium tracking-wide border whitespace-nowrap shrink-0 ${DATA_STATUS_STYLES[status]}`}
    >
      {status}
    </span>
  );
}

export function DatabaseStatusText({
  status,
}: {
  status: DatabaseHealthStatus;
}) {
  if (status === "CONNECTED") {
    return (
      <span className="font-mono text-xs font-medium text-[#00C087]">
        CONNECTED
      </span>
    );
  }
  if (status === "NOT_CONFIGURED") {
    return (
      <span className="font-mono text-xs font-medium text-[#D4AF37]">
        NOT_CONFIGURED
      </span>
    );
  }
  return (
    <span className="font-mono text-xs font-medium text-[#F6465D]">
      UNAVAILABLE
    </span>
  );
}

export function SelfTestStatusText({ status }: { status: SelfTestStatus }) {
  if (status === "PASS") {
    return (
      <span className="font-mono text-xs font-semibold text-[#00C087]">
        PASS
      </span>
    );
  }
  if (status === "SKIPPED") {
    return (
      <span className="font-mono text-xs font-semibold text-[#D4AF37]">
        SKIPPED
      </span>
    );
  }
  return (
    <span className="font-mono text-xs font-semibold text-[#F6465D]">FAIL</span>
  );
}
