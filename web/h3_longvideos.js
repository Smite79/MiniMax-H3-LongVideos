import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "H3LongVideos.Notices",
    setup() {
        api.addEventListener("h3longvideos.toast", (event) => {
            const detail = event.detail || {};
            const toast = app.extensionManager && app.extensionManager.toast;
            if (toast && typeof toast.add === "function") {
                toast.add({
                    severity: detail.severity || "info",
                    summary: "H3 Long Videos",
                    detail: detail.text || "",
                    life: detail.life ?? 8000,
                });
            }
        });
    },
});
