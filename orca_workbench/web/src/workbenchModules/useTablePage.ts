import { useEffect, useState } from "react";
import type { TableQuery } from "../api";
import { WorkbenchHttpError } from "../api";
import type { CompleteTableData, TablePageSource } from "./tableQuerySource";

export function useTablePage(source: TablePageSource | undefined, tableId: string, query: TableQuery,
  offset: number, limit: number, all: boolean) {
  const key = JSON.stringify([tableId, query.text, query.sort, query.descending, offset, limit, all]);
  const [attempt, retry] = useState(0);
  const [state, setState] = useState<{source?: TablePageSource; key: string; data?: CompleteTableData; error?: string; conflict?: boolean}>({key: ""});
  useEffect(() => {
    if (!source) return;
    let current = true;
    const controller = new AbortController();
    setState({source, key});
    // Debounce global search without delaying ordinary page/selection changes.
    const timer = setTimeout(() => {
      void (all ? source.complete(tableId, query, controller.signal) : source.page(tableId, query, offset, limit)).then(data => {
        if (current && !source.signal.aborted) setState({source, key, data});
      }).catch(error => {
        if (current && !source.signal.aborted) setState({source, key, error: error instanceof Error ? error.message : String(error),
          conflict: error instanceof WorkbenchHttpError && error.status === 409});
      });
    }, query.text ? 120 : 0);
    return () => {current = false; controller.abort(); clearTimeout(timer);};
  }, [source, key, attempt]);
  const selected = state.source === source && state.key === key ? state : undefined;
  return {data: selected?.data, error: selected?.error, busy: Boolean(source && !selected?.data && !selected?.error),
    retry: () => selected?.conflict && source?.refresh ? source.refresh() : retry(value => value + 1)};
}
