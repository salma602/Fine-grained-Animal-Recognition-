"""Accuracy panel for the Integrated Test page. It is shown automatically after a run.

    show_evaluation_panel(output)      # output = what integrated_service.run_uploads returned

Default: the ground truth is read from the image names (Oxford style: Abyssinian_12.jpg,
american_bulldog_5.jpg); images with other names are skipped. A CSV / TXT ground truth can be used instead.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.evaluation import integrated_eval as ev


def show_evaluation_panel(output):
    preds = {Path(i["name"]).stem: i["lines"] for i in output["items"] if not i["error"] and i["lines"]}
    if not preds:
        return

    with st.container(border=True):
        st.markdown("### Accuracy")
        source = st.radio(
            "Ground truth",
            ["Image names (automatic)", "CSV file", "TXT files"],
            horizontal=True,
            key="eval_source",
            label_visibility="collapsed",
        )

        truth = None
        if source == "CSV file":
            f = st.file_uploader("CSV with the columns: name, class, subclass", type=["csv"], key="eval_csv")
            if f is not None:
                truth = ev.truth_from_csv_text(f.getvalue().decode("utf-8-sig"))
        elif source == "TXT files":
            files = st.file_uploader("One .txt per image (line 1: class, line 2: subclass), same names as the images",
                                     type=["txt"], accept_multiple_files=True, key="eval_txt")
            if files:
                truth = ev.truth_from_texts((Path(f.name).stem, f.getvalue().decode("utf-8-sig")) for f in files)
        else:
            truth = ev.truth_from_filenames(list(preds), only_matching=True)
            st.caption("Computed from the image names (e.g. `Abyssinian_12.jpg`, `american_bulldog_5.jpg`). "
                       "Images with other names are skipped.")

        if truth is None:
            st.info("Upload the ground truth to see the accuracy.")
            return

        try:
            rows, stats, missing = ev.compare(preds, truth)
        except Exception as e:
            st.error(f"Could not compare with the ground truth: {e}")
            return
        if not rows:
            st.info("No image matched a ground truth. Name the images like `Abyssinian_12.jpg`, "
                    "or provide a CSV / TXT ground truth.")
            return

        overall = ev.overall_class_accuracy(stats)
        st.metric(f"Overall class accuracy ({len(rows)} images)", f"{overall:.1%}")
        for s in ev.summarize(stats):
            st.markdown(f"**{s['animal']}** · {s['n']} image(s)")
            cols = st.columns(2 + len(s["subs"]))
            cols[0].metric("Class accuracy", f"{s['class_acc']:.1%}")
            for col, (label, acc) in zip(cols[1:], s["subs"]):
                col.metric(f"Subclass ({label})", f"{acc:.1%}")
            cols[-1].metric("Correct in at least one", f"{s['any_acc']:.1%}")

        if missing:
            st.caption(f"Skipped (no ground truth): {len(missing)} image(s)")

        bad = ev.mistakes(rows)
        with st.expander(f"Mistakes ({len(bad)})"):
            if bad:
                st.dataframe(pd.DataFrame(bad, columns=ev.COLUMNS).drop(columns=["class_ok", "any_subclass_ok"]),
                             use_container_width=True, hide_index=True)
            else:
                st.write("No mistakes.")
        st.download_button("Download evaluation (.csv)",
                           pd.DataFrame(rows, columns=ev.COLUMNS).to_csv(index=False),
                           file_name="evaluation.csv", mime="text/csv")