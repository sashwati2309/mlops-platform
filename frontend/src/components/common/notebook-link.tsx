import { BookOpenCheck, ExternalLink } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { CodeBlock } from "@/components/ui/code-block";
import {
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { useNotebookLink } from "@/lib/api/hooks";

/** A Python string literal for a name (JSON's escapes are valid Python too). */
const py = (value: string) => JSON.stringify(value);

const CONNECT = `import os
from getpass import getpass

import pandas as pd
from driftwise_client import Client

# Your API key (Settings -> API keys). JupyterLab never shares the console's sign-in.
client = Client(api_key=os.environ.get("DRIFTWISE_API_KEY") or getpass("Driftwise API key: "))`;

export function modelSnippet(model: string): string {
  return `${CONNECT}

model = client.model(${py(model)})
print(model["display_name"], "champion", model["champion"])

reports = client.drift_reports(${py(model)}, limit=20)
pd.DataFrame(reports)[["created_at", "drift_share", "dataset_drift"]]`;
}

export function datasetSnippet(id: number): string {
  return `${CONNECT}

dataset = client.request("GET", "/datasets/${id}")
print(dataset["name"], dataset["n_rows"], "rows")

# One row per input: mean, spread, quartiles and missing values.
profile = pd.DataFrame(dataset["profile"]["features"]).T.drop(columns="histogram")
profile`;
}

/** The address of a file in JupyterLab, for the examples copied into the workspace. */
export function notebookFile(url: string, file: string): string {
  return `${url}/lab/tree/examples/${file}`;
}

interface NotebookTarget {
  /** What the code is about, e.g. the model's name. */
  title: string;
  code: string;
  /** The example notebook to open. */
  file: string;
}

/**
 * "Open in notebook" as a button. Shown only while the `notebooks` part is on and
 * `DRIFTWISE_NOTEBOOK_URL` is set. Never embedded: JupyterLab can run any code and has its own
 * sign-in.
 */
export function OpenInNotebook(target: NotebookTarget) {
  const url = useNotebookLink();
  const [open, setOpen] = useState(false);
  if (!url) return null;
  return (
    <>
      <Button variant="secondary" size="sm" onClick={() => setOpen(true)}>
        <BookOpenCheck className="max-sm:hidden" /> Open in notebook
      </Button>
      <NotebookDialog {...target} url={url} open={open} onOpenChange={setOpen} />
    </>
  );
}

/** Copy-ready code and a link that opens JupyterLab in a new tab. */
export function NotebookDialog({
  title,
  code,
  file,
  url,
  open,
  onOpenChange,
}: NotebookTarget & { url: string; open: boolean; onOpenChange: (open: boolean) => void }) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="lg">
        <DialogHeader>
          <DialogTitle>Open {title} in a notebook</DialogTitle>
          <DialogDescription>
            Paste this into a notebook in JupyterLab. It opens in a new tab and asks for its own
            token or password: it does not use your console sign-in, and the code there runs with
            the API key you give it.
          </DialogDescription>
        </DialogHeader>
        <DialogBody>
          <CodeBlock code={code} language="python" />
        </DialogBody>
        <DialogFooter>
          <Button variant="secondary" size="sm" onClick={() => onOpenChange(false)}>
            Close
          </Button>
          <Button size="sm" asChild>
            <a href={notebookFile(url, file)} target="_blank" rel="noopener noreferrer">
              Open JupyterLab <ExternalLink />
              <span className="sr-only">(opens in a new tab)</span>
            </a>
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
