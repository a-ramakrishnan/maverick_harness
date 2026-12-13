import { useEffect, useState, type ReactNode } from "react";
import { HarnessContext, HarnessStore } from "./harness-store";

export function HarnessProvider({ children }: { children: ReactNode }) {
  const [store] = useState(() => new HarnessStore());
  useEffect(() => store.start(), [store]);
  return <HarnessContext.Provider value={store}>{children}</HarnessContext.Provider>;
}
