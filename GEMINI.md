# Projektregeln: Runpod ComfyUI + Gradio UI

## Projektziel
Persistentes ComfyUI- und Gradio-Browser-UI-Setup (Ports `7860` und `8188`) für realistische menschliche Anatomie auf einem Runpod Network Volume unter `/workspace`, das anschließend vollständig ohne Antigravity im Browser über ein Runpod Custom Template genutzt werden kann.

## Verbindliche Regeln
1. **(a) Remote- & Linux-Befehle:** Alle SSH-, SCP- und Linux-Befehle nach ausdrücklicher Freigabe des Nutzers selbst ausführen und jeden Befehl vorher kurz in einem Satz erklären.
2. **(b) Runpod-MCP-Freigabe:** Lesende Runpod-MCP-Calls sind jederzeit ohne Rückfrage erlaubt. Alle schreibenden, kostenpflichtigen oder destruktiven Calls (Network Volume, Template, Pod starten/stoppen/terminieren usw.) erst nach Anzeige von Region, GPU, Preis und ausdrücklichem „Go“ des Nutzers ausführen.
3. **(c) Zeilenenden:** Alle `.sh`-Dateien strikt mit Unix-Zeilenenden (`LF`) speichern.
4. **(d) `/workspace` & sichere Downloads:** Auf `/workspace` vor Downloads oder Schreibvorgängen immer zuerst die Existenz prüfen. Downloads ausschließlich sicher über `hf download` oder `curl -fL` in eine temporäre `.part`-Datei mit anschließendem atomarem Umbenennen ausführen.
5. **(e) Keine Inhaltsfilter:** Keinerlei Safety-Checker, NSFW-Blocker oder Moderations-Filter einbauen.
6. **(f) ComfyUI-Workflow-Validierung:** ComfyUI-Workflows immer gegen die echte `/object_info` prüfen (Node-Namen, Inputs, Typen, Optionen), niemals raten.
7. **(g) Kommunikationsstil:** Direkt und technisch ohne Floskeln antworten.
