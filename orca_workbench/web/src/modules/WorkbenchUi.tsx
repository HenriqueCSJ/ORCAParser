import type { HTMLAttributes, ReactNode } from "react";

/** Shared application furniture. Scientific content and severity remain plugin-owned. */
export function WorkbenchPanel({ title, description, actions, children, className = "", ...attributes }: {
  title?: string; description?: string; actions?: ReactNode; children: ReactNode; className?: string;
} & Omit<HTMLAttributes<HTMLElement>, "title">) {
  return <section {...attributes} className={`wb-panel ${className}`}>
    {(title || description || actions) && <div className="wb-panel-header">
      <div>{title && <h3>{title}</h3>}{description && <p>{description}</p>}</div>
      {actions && <div className="wb-actions">{actions}</div>}
    </div>}
    {children}
  </section>;
}

export function WorkbenchToolbar({ label, children }: { label: string; children: ReactNode }) {
  return <div className="wb-toolbar" role="group" aria-label={label}>{children}</div>;
}

export function WorkbenchField({ label, children }: { label: string; children: ReactNode }) {
  return <label className="wb-field"><span>{label}</span>{children}</label>;
}

export function WorkbenchNotice({ tone = "info", children }: {
  tone?: "info" | "warning" | "error" | "success"; children: ReactNode;
}) {
  return <div className={`wb-notice ${tone}`} role={tone === "error" ? "alert" : "note"}>{children}</div>;
}
