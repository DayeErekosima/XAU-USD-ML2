import { useEffect, useState } from "react";

export interface ClockSnapshot {
  utcTime: string;
  utcDate: string;
  localTime: string;
  localZone: string;
}

function formatClocks(now: Date): ClockSnapshot {
  const pad = (n: number) => String(n).padStart(2, "0");

  const utcTime = `${pad(now.getUTCHours())}:${pad(now.getUTCMinutes())}:${pad(now.getUTCSeconds())} UTC`;
  const utcDate = `${now.getUTCFullYear()}-${pad(now.getUTCMonth() + 1)}-${pad(now.getUTCDate())}`;

  const localTime = `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
  let localZone = "LOC";
  try {
    const tzName = Intl.DateTimeFormat(undefined, { timeZoneName: "short" })
      .formatToParts(now)
      .find((part) => part.type === "timeZoneName")?.value;
    if (tzName) {
      localZone = tzName;
    }
  } catch {
    localZone = "LOC";
  }

  return { utcTime, utcDate, localTime, localZone };
}

export function useClocks(): ClockSnapshot {
  const [clocks, setClocks] = useState<ClockSnapshot>(() =>
    formatClocks(new Date())
  );

  useEffect(() => {
    const id = window.setInterval(() => {
      setClocks(formatClocks(new Date()));
    }, 1000);
    return () => window.clearInterval(id);
  }, []);

  return clocks;
}
