"""Build the IEEE-format coursework report from the verified analysis outputs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt
from docx.oxml.ns import qn


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def replace_text_preserving_format(paragraph, text: str) -> None:
    """Replace a paragraph's text while retaining its first run's formatting."""
    if not paragraph.runs:
        paragraph.add_run(text)
        return
    paragraph.runs[0].text = text
    for run in paragraph.runs[1:]:
        run._element.getparent().remove(run._element)


def remove_body_after_title(document: Document) -> None:
    """Keep the cover and title section; remove the sample paper body."""
    body = document.element.body
    title_section_paragraph = document.paragraphs[47]._p
    children = list(body)
    start = children.index(title_section_paragraph) + 1
    for child in children[start:]:
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def add_paragraph(document: Document, style: str, text: str, recorded: list[tuple[str, str]]) -> None:
    paragraph = document.add_paragraph(text, style=style)
    recorded.append((style, text))


def add_external_hyperlink(paragraph, url: str, text: str) -> None:
    """Insert a clickable external link while preserving paragraph styling."""
    relationship_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship_id)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    properties.extend([color, underline])
    run.append(properties)
    value = OxmlElement("w:t")
    value.text = text
    run.append(value)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def add_figure(document: Document, path: Path, caption: str, recorded: list[tuple[str, str]]) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(path), width=Inches(3.18))
    caption_paragraph = document.add_paragraph(caption, style="IEEE Figure Caption Multi-Lines")
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    recorded.append(("figure_caption", caption))


def word_count(records: list[tuple[str, str]]) -> int:
    """Count words in analytical prose, excluding captions and references."""
    excluded = {"figure_caption", "reference", "table_caption"}
    text = " ".join(value for style, value in records if style not in excluded)
    return len(re.findall(r"\b[\w'-]+\b", text))


def build_report(
    template: Path,
    output_path: Path,
    student_name: str,
    student_id: str,
    student_email: str,
    github_url: str,
    figure_dir: Path | None = None,
) -> int:
    """Create a report that retains the supplied cover and IEEE section styles."""
    document = Document(template)
    figure_dir = figure_dir or PROJECT_ROOT / "submission" / "figures"

    replace_text_preserving_format(
        document.paragraphs[42],
        "Evidence-Based Cleaning of Robot Demonstration Data",
    )
    replace_text_preserving_format(document.paragraphs[43], student_name)
    replace_text_preserving_format(
        document.paragraphs[44],
        "School of Intelligent Manufacturing Ecosystem, XJTLU",
    )
    replace_text_preserving_format(document.paragraphs[45], student_email)

    # The cover sheet has two tables: identity and school/email.
    if len(document.tables) >= 3:
        identity = document.tables[1]
        identity.cell(1, 0).text = student_name
        identity.cell(1, 1).text = student_id
        identity.cell(3, 0).text = "School of Intelligent Manufacturing Ecosystem"
        identity.cell(3, 1).text = student_email
        for cell in (identity.cell(3, 0), identity.cell(3, 1)):
            cell.paragraphs[0].paragraph_format.space_before = Pt(0)
            cell.paragraphs[0].paragraph_format.space_after = Pt(0)
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(9)

    remove_body_after_title(document)
    records: list[tuple[str, str]] = []

    abstract = (
        "Abstract—Robot demonstration datasets support imitation learning, process monitoring and "
        "quality assurance, but a single corrupted recording can propagate unreliable behaviour into "
        "downstream models. This study develops a reproducible, explainable workflow for identifying "
        "potentially abnormal episodes in a 248-file HDF5 pick-and-place dataset. Every file is checked "
        "for schema, sequence-length consistency, finite values, action-state equality, trajectory "
        "discontinuities, gripper behaviour and image quality. Candidate thresholds are estimated from "
        "the observed cohort and severe image-quality floors are applied independently. The audit covers "
        "86,799 time steps and 6.42 GB of source data. All files were readable, structurally consistent "
        "and numerically valid. Thirteen episodes reached at least one review threshold, mainly because "
        "of rapid position or rotation changes, large gripper transitions, frequent gripper adjustments "
        "or relative start/end pose differences. Frame-level review showed that these were legitimate "
        "manipulation or post-placement variations rather than recording defects. The final cleaned set "
        "therefore retains all 248 episodes. These findings demonstrate why novelty or unusual motion "
        "should trigger review, not automatic deletion, when ground-truth labels are unavailable."
    )
    add_paragraph(document, "IEEE Abtract", abstract, records)
    add_paragraph(
        document,
        "Normal",
        "Keywords—robot demonstration data; data cleaning; anomaly detection; multimodal quality "
        "assurance; reproducible analytics",
        records,
    )

    sections = [
        (
            "Introduction",
            [
                "Manufacturing is increasingly shaped by data-intensive automation, yet the value of a "
                "large dataset depends on whether its individual observations are suitable for the intended "
                "decision [1]. In robot learning, demonstrations integrate command sequences, proprioceptive "
                "states and camera observations. Modern imitation-learning pipelines can exploit thousands "
                "of such trajectories [1], [2], but learning algorithms normally assume that malformed or "
                "misleading demonstrations have already been controlled. Episode-level quality assurance is "
                "therefore part of the data product, not a preliminary technical detail.",
                "The selected course scenario presents a practical quality problem. Robot episodes are "
                "provided without abnormality labels, timestamps or confirmed physical units. The curator "
                "must identify files that need investigation, inspect supporting evidence and produce an "
                "auditable clean set while preserving the original data. This setting resembles real "
                "industrial data work: labels are incomplete, the cost of deleting a valid demonstration "
                "is real, and an analyst must distinguish a fault from legitimate process variation.",
                "This report asks whether a compact set of interpretable trajectory and image indicators "
                "can support that decision reliably. The work makes three contributions. First, it creates "
                "a reproducible end-to-end audit covering every episode and time step. Second, it combines "
                "cohort-relative trajectory thresholds with absolute severe-quality floors and a "
                "state-to-image consistency check. Third, it documents a frame-level review protocol and "
                "translates automated flags into defensible retain or exclude decisions. The analysis does "
                "not claim that all retained demonstrations are perfect; it establishes that none of the "
                "available evidence justifies exclusion.",
            ],
        ),
        (
            "Problem Definition",
            [
                "The analytical task is unsupervised episode screening. For each source file, the system "
                "should answer two questions: does the recording contain evidence of a quality or task "
                "failure, and is there enough evidence to exclude the entire episode? The intended user is "
                "a dataset curator who prepares robot demonstrations for later model development. The "
                "operational decision is binary—retain or exclude—but automated detections are candidates, "
                "not final labels.",
                "The first objective is to establish the dataset's typical structure and numerical range. "
                "The second is to quantify trajectory discontinuities, unusual endpoints, gripper changes, "
                "frame repetition, image quality and visual motion. The third is to inspect every candidate "
                "using aligned trajectory plots and camera frames. The fourth is to export unchanged copies "
                "and verify that every source file appears exactly once. Success means complete accounting, "
                "transparent criteria, file-level integrity and decisions that do not rely on length, "
                "rarity or path difference alone.",
            ],
        ),
        (
            "Dataset description",
            [
                "The supplied directory contains 248 episode_XXXXXX.hdf5 files numbered from 000000 "
                "to 000250. Source identifiers 000087, 000201 and 000202 are absent. Total source size "
                "is 6,417,530,744 bytes, and the 248 files contain 86,799 time steps. The audit records "
                "the gaps rather than treating missing files as implicit abnormalities.",
                "Each readable episode stores /observations/qpos with shape (T, 7), /action with shape "
                "(T, 7), and /observations/images/front with shape (T, 224, 224, 3). State columns 0-2 "
                "contain position, columns 3-5 contain three rotation components and column 6 contains a "
                "normalised gripper value expected to lie in [0, 1]. The scenario states that action equals "
                "the current state in this release; equality is therefore checked as a schema property and "
                "is not treated as leakage or abnormality.",
                "Episode length ranges from 308 to 409 steps, with a median of 351 and an interquartile "
                "range of 337-370. This variation is compatible with different motion durations and is not "
                "used as an exclusion criterion. Because timestamps, position units, rotation convention "
                "and sampling frequency are unavailable, change indicators are defined per consecutive "
                "time step. They support relative screening but are not interpreted as physical velocity or "
                "acceleration.",
            ],
        ),
        (
            "Methodology",
            [
                "The workflow is implemented in Python and divided into scan, review, figure generation "
                "and copy stages. HDF5 datasets are inspected without modifying the source. For each file, "
                "the scanner checks required dataset paths, dimensions, equal sequence lengths, image shape, "
                "finite values and action-state equality. A file is structurally valid only when all checks "
                "pass. Failed files would be retained in the review table as explicit invalid records rather "
                "than silently ignored.",
                "Trajectory indicators are calculated for every transition. Position and rotation steps "
                "are Euclidean norms over columns 0-2 and 3-5, respectively. The gripper step is the "
                "absolute change in column 6. These definitions do not assume a common unit across columns "
                "and remain valid even if rotation follows a non-physical convention. Gripper direction "
                "changes are counted after excluding zero-change transitions.",
                "Image indicators are streamed from each file to limit memory use. Brightness and contrast "
                "summarise illumination, while dark and saturated pixel fractions detect severe under- or "
                "over-exposure. Edge energy is measured by the variance of a discrete Laplacian and is used "
                "as a relative sharpness score. Consecutive frames are average-pooled to 32 × 32 grayscale "
                "thumbnails; mean absolute difference captures visual change, and exact equality detects "
                "repeated frames. Pixel values remain in their recorded eight-bit scale.",
                "The state-image mismatch check tests whether unusually large changes in robot state are "
                "accompanied by unusually small visual changes. Within each episode, a transition is marked "
                "when position change exceeds the 85th percentile and thumbnail difference falls below the "
                "20th percentile. These within-episode ranks avoid assuming that one camera viewpoint should "
                "have the same motion scale as every other episode. Five or more such transitions trigger "
                "review; the indicator is evidence of possible projection or synchronisation limitations, "
                "not proof of dropped frames.",
                "Candidate cut-offs are the 99.5th percentile of each episode-level maximum for position "
                "step, rotation step, gripper step, image difference and gripper switching count. Initial "
                "and final poses are compared using median and MAD scaling across the cohort, followed by "
                "a three-axis robust distance and its 99.5th percentile. The extreme tail is used because "
                "the task requires review candidates, not automatic classification. If the observations "
                "were approximately unimodal, this policy would select roughly one file per metric on "
                "average. Multiple indicators can overlap, so the union is reported explicitly.",
                "Severe image-quality floors are kept separate from cohort quantiles: minimum sharpness "
                "below 75, dark-pixel fraction above 0.5 or saturated-pixel fraction above 0.25. These "
                "floors describe cases that would impair interpretation rather than merely uncommon images. "
                "A repeated-frame run of three or more transitions would also trigger review. Absolute and "
                "relative thresholds are written to a separate audit file so that every flag is traceable.",
                "Automated candidates are reviewed using two evidence views. A contact sheet samples the "
                "sequence and includes frames around each numeric peak; a signal plot aligns position, "
                "rotation, gripper and image differences. Reviewers then ask whether the suspected problem "
                "has a coherent physical explanation, whether the image sequence remains continuous and "
                "whether the demonstration achieves the visible placement. A flag may be retained with a "
                "written justification. Every excluded episode requires a corresponding row in "
                "episode_review.csv and is copied to abnormal/; retained files are copied to clean/.",
                "Output integrity is checked after copying. The script verifies that review and source "
                "identifier sets match, that no episode is assigned twice, and that source and destination "
                "SHA-256 hashes are equal. Random seeds are not required because the pipeline uses no "
                "stochastic model. Inputs, thresholds, dependencies, execution order and frame-index "
                "conventions are recorded in the repository.",
            ],
        ),
        (
            "Experiments and results",
            [
                "All 248 files were readable. Every episode had matching trajectory, action and image "
                "lengths, seven-dimensional state/action vectors, 224 × 224 RGB images and finite numeric "
                "values. Action equalled state at every checked time step, as expected for this release. No "
                "episode had a repeated-frame run, and the largest observed dark-pixel fraction was 0.152, "
                "well below the 0.5 severe-darkness floor. The minimum episode sharpness score was 134.7, "
                "above the 75 floor. Maximum saturated-pixel fraction was 0.0154, below 0.25. These checks "
                "show that none of the files has an obvious recording-quality defect.",
                "The image overview in Fig. 1 shows that episode lengths vary systematically while median "
                "sharpness and median visual motion remain in a comparatively narrow band. The scatter of "
                "motion indicators in Fig. 2 confirms that most files form one broad cloud. A small number "
                "of far-separated points are exactly the cases that should be inspected; separation alone "
                "is not considered proof of corruption. The translated trajectory view in Fig. 3 also "
                "shows that candidate paths largely follow the same workspace corridor as the cohort.",
            ],
        ),
        (
            "Candidate review",
            [
                "Thirteen episodes (5.24%) reached at least one triage rule. Table I summarises the rules "
                "and the number of episodes exceeding each threshold. The counts overlap, which is expected "
                "when a fast placement combines translation, rotation, gripper movement and visual change.",
            ],
        ),
    ]

    for heading, paragraphs in sections:
        add_paragraph(document, "IEEE Heading 1", heading, records)
        for paragraph in paragraphs:
            add_paragraph(document, "IEEE Paragraph", paragraph, records)
        if heading == "Experiments and results":
            add_figure(
                document,
                figure_dir / "fig_dataset_overview.png",
                "Fig. 1. Episode length and visual-quality distributions across 248 recordings. "
                "Episode length is not used as an abnormality criterion.",
                records,
            )
            add_figure(
                document,
                figure_dir / "fig_candidate_scatter.png",
                "Fig. 2. Maximum per-step position and rotation changes. Red points triggered review; "
                "they are not automatically abnormal.",
                records,
            )
            add_figure(
                document,
                figure_dir / "fig_trajectory_paths.png",
                "Fig. 3. Translated XY paths for all episodes and selected vertical trajectories. "
                "Candidate paths overlap the normal workspace corridor.",
                records,
            )

    table_caption = document.add_paragraph("TABLE I\nCandidate Triage Rules", style="IEEE Table Caption")
    table_caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    table_caption.paragraph_format.keep_with_next = True
    rows = [
        ("Rule", "Threshold", "Files"),
        ("Max position step", "> 0.01665", "2"),
        ("Max rotation step", "> 0.11695", "2"),
        ("Max gripper step", "> 0.65176", "2"),
        ("Max image difference", "> 8.01387", "2"),
        ("Gripper switches", "> 113.48", "2"),
        ("Start/end pose distance", "> 10.31 / 21.18", "4"),
        ("State-image mismatch", "≥ 5 transitions", "1"),
        ("Unique flagged episodes", "Union of rules", "13"),
    ]
    table = document.add_table(rows=len(rows), cols=3)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [Inches(1.55), Inches(1.05), Inches(0.48)]
    for row_index, values in enumerate(rows):
        for column_index, value in enumerate(values):
            cell = table.cell(row_index, column_index)
            cell.width = widths[column_index]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.text = value
            for run in cell.paragraphs[0].runs:
                run.font.name = "Times New Roman"
                run.font.size = Pt(8)
                run.font.bold = row_index == 0
            cell.paragraphs[0].paragraph_format.keep_with_next = row_index < len(rows) - 1
        row_properties = table.rows[row_index]._tr.get_or_add_trPr()
        row_properties.append(row_properties.makeelement(qn("w:cantSplit"), {}))
    header_property = qn("w:tblHeader")
    header_element = table.rows[0]._tr.get_or_add_trPr().makeelement(header_property, {})
    table.rows[0]._tr.get_or_add_trPr().append(header_element)

    result_paragraphs = [
        "Episode 000080 contains the largest position step and one of the largest image differences. "
        "At transitions 224-226, position, rotation, gripper and visual changes occur together. Figure 4 "
        "shows the gripper approaching and releasing the object into the blue tray; frames before and after "
        "form a continuous sequence. The event is fast but physically coherent.",
        "Episode 000147 contains the largest rotation step around transition 113-114 and a large gripper "
        "change near the same phase. Its images evolve across successive frames and the object is placed "
        "successfully. Episode 000206 has the highest gripper switching count, but inspection shows many "
        "small adjustments rather than a prolonged invalid value. Episodes 000151 and 000154 have unusual "
        "initial poses; the remainder of each path is smooth and terminates with a valid placement.",
        "Episode 000247 is the main borderline case. Its rotation peak at 143-144 has only a modest "
        "thumbnail change, as shown in Fig. 5 and Fig. 6. A single camera can underrepresent rotation when "
        "motion is partly in depth, and the adjacent frames remain continuous. Later frames show the object "
        "in the tray. The omission of a timestamp means that a dropped frame cannot be ruled out, but no "
        "positive evidence supports exclusion. It is therefore retained with an explicit note.",
    ]
    for paragraph in result_paragraphs:
        add_paragraph(document, "IEEE Paragraph", paragraph, records)
    add_figure(
        document,
        figure_dir / "fig_rapid_transition.png",
        "Fig. 4. Episode 000080 around its largest coordinated movement. The approach, release and "
        "retraction remain visually continuous.",
        records,
    )
    for paragraph in [
        "The full review table records all 248 decisions and the measured indicator values. No file met "
        "an exclusion criterion. Before and after cleaning therefore contain the same 248 episodes and "
        "86,799 time steps. This is a substantive result: the audit does not manufacture anomalies to "
        "justify the cleaning step. It demonstrates that different lengths, endpoints and paths are "
        "compatible with valid recordings in this unlabelled cohort.",
    ]:
        add_paragraph(document, "IEEE Paragraph", paragraph, records)
    add_figure(
        document,
        figure_dir / "fig_borderline_rotation.png",
        "Fig. 5. Borderline episode 000247 around the rotation peak. Camera frames change modestly, "
        "yet the sequence remains continuous.",
        records,
    )
    add_figure(
        document,
        figure_dir / "fig_borderline_signals.png",
        "Fig. 6. Aligned indicators for episode 000247. The isolated rotation peak has no accompanying "
        "freeze or invalid-state pattern.",
        records,
    )

    add_paragraph(document, "IEEE Heading 1", "Discussions", records)
    discussions = [
        "The result is best interpreted as evidence for retention, not evidence of perfect labels. No "
        "ground truth is supplied, so precision, recall and false-exclusion rates cannot be estimated. A "
        "hidden task failure could occur while all selected indicators remain inside their normal range. "
        "Conversely, a valid but unusual motion can exceed the cohort threshold. These asymmetric risks "
        "explain why automated detections are only candidates and why manual evidence is recorded.",
        "Threshold choice reflects this trade-off. A stricter extreme tail would reduce review workload "
        "but increase the chance of missing a defect. A looser threshold would flag many valid movements "
        "with different velocity profiles or task stages. The 99.5th percentile is a pragmatic screening "
        "rule, not a calibrated probability. In deployment, thresholds should be reviewed when the robot, "
        "camera, task mix or sampling configuration changes. Threshold drift should be monitored separately "
        "for each workstation and process.",
        "The study also exposes information limits. Without timestamps, repeated images or sparse visual "
        "change cannot establish dropped frames. Without physical units, a position jump cannot be labelled "
        "unsafe. Without task labels and a second camera, occlusion and object status remain partly "
        "ambiguous. A future version should add capture timestamps, commanded versus measured states, "
        "calibration metadata and task success indicators. These additions would support stronger "
        "synchronisation tests and improve the interpretation of gripper events.",
        "For operation, a three-level workflow is appropriate. Low scores can pass automatically; medium "
        "scores should be queued for human review; severe schema failures or prolonged image corruption "
        "should block release. Each decision should record the rule, threshold version, frame evidence and "
        "reviewer. Retained observations should keep their source hash and review history so that training "
        "datasets can be reconstructed after a later policy change. The cleaned directory is therefore a "
        "snapshot of a governed process rather than an unexplained folder of files.",
        "The data-governance controls follow the scenario's restrictions. Raw recordings remain local and "
        "are not uploaded to a public repository or external generative-AI service. Outputs contain "
        "aggregated metrics and selected frames already supplied for the assessment; they do not add "
        "personally identifying information. Identifiers are restricted to existing file names. Access "
        "should be limited to the assessment team, and copies should be deleted after the approved module "
        "retention period. The code uses a command-line data path instead of an absolute private path.",
        "If this workflow were deployed in manufacturing, legal and ethical review would be needed before "
        "using exclusions for employment, safety or production decisions. An AI management system such as "
        "ISO/IEC 42001 provides a useful governance structure [6], while the EU AI Act illustrates how "
        "obligations can depend on the intended use and risk context [7]. Here the system supports data "
        "curation rather than controlling a robot directly. That narrower use should be documented, with "
        "human approval retained for exclusions that affect model training or operational evidence.",
    ]
    for paragraph in discussions:
        add_paragraph(document, "IEEE Paragraph", paragraph, records)

    add_paragraph(document, "IEEE Heading 1", "Conclusions", records)
    conclusions = [
        "This study produced a reproducible, episode-level quality audit for 248 robot demonstrations. "
        "The evidence set covers 86,799 time steps, diverse episode lengths and all required trajectory and "
        "camera arrays. Thirteen episodes triggered at least one review rule, but none showed sufficient "
        "evidence of corruption or task failure to justify exclusion. The final set therefore retains every "
        "source episode, with unchanged content verified by hash.",
        "The broader lesson is that anomaly scores need an interpretive layer. Unusual motion often marks "
        "the key manipulation phase, not a bad recording. Transparent thresholds, aligned multimodal "
        "evidence, explicit borderline decisions and output checks make cleaning auditable without "
        "pretending that unlabelled data provide certainty. The next practical step is to add timestamps "
        "and task-outcome signals, then recalibrate the same workflow with labelled cases.",
    ]
    for paragraph in conclusions:
        add_paragraph(document, "IEEE Paragraph", paragraph, records)

    add_paragraph(document, "IEEE Heading 1", "Use of Generative AI", records)
    add_paragraph(
        document,
        "IEEE Paragraph",
        "OpenAI Codex was used to assist with code drafting, debugging, numerical checks and language "
        "editing. Generated code was executed against the local dataset; reported values were reproduced "
        "from program outputs, and representative frame sequences were visually inspected. The author "
        "remains responsible for verifying the analysis, interpretation and final submission.",
        records,
    )

    references = [
        "T. Z. Zhao, V. Kumar, S. Levine, and C. Finn, “Learning fine-grained bimanual manipulation with low-cost hardware,” arXiv:2304.13705, 2023.",
        "C. Chi et al., “Diffusion policy: Visuomotor policy learning via action diffusion,” arXiv:2303.04137, 2023.",
        "V. Chandola, A. Banerjee, and V. Kumar, “Anomaly detection: A survey,” ACM Comput. Surv., vol. 41, no. 3, pp. 1–58, 2009.",
        "L. Ruff et al., “A unifying review of deep and shallow anomaly detection,” Proc. IEEE, vol. 109, no. 5, pp. 756–865, 2021.",
        "The HDF Group, “HDF5 User Guide,” The HDF Group. [Online]. Available: https://docs.hdfgroup.org/hdf5/",
        "Information Technology—Artificial Intelligence—Management System, ISO/IEC 42001:2023, 2023.",
        "Regulation (EU) 2024/1689 of the European Parliament and of the Council laying down harmonised rules on artificial intelligence, Official Journal of the European Union, 2024.",
        "A. Gandomi and M. Haider, “Beyond the hype: Big data concepts, methods, and analytics,” Int. J. Inf. Manage., vol. 35, no. 2, pp. 137–144, 2015.",
    ]
    heading = document.add_paragraph("References", style="IEEE Heading 1")
    for reference in references:
        paragraph = document.add_paragraph(reference, style="IEEE Reference Item")
        records.append(("reference", paragraph.text))

    appendix = document.add_paragraph("Appendix", style="IEEE Heading 1")
    appendix.paragraph_format.keep_with_next = True
    repository_paragraph = document.add_paragraph(style="IEEE Paragraph")
    repository_paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    repository_paragraph.add_run("Source code repository: ")
    add_external_hyperlink(repository_paragraph, github_url, github_url)
    repository_paragraph.add_run(
        ". The repository contains the code, README, requirements and sanitized review table, "
        "but not the restricted HDF5 files or camera frames."
    )
    records.append(("IEEE Paragraph", repository_paragraph.text))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)
    count = word_count(records)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--template",
        type=Path,
        required=True,
        help="Path to MFE411TC_Coursework_ReportFormat.docx.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "submission" / "MFE411TC_Report.docx",
    )
    parser.add_argument("--student-name", default="[Student Name]")
    parser.add_argument("--student-id", default="[Student ID]")
    parser.add_argument("--student-email", default="[Student Email]")
    parser.add_argument("--github-url", default="[GitHub repository URL]")
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=PROJECT_ROOT / "submission" / "figures",
        help="Folder containing the six report figures.",
    )
    args = parser.parse_args()
    count = build_report(
        args.template,
        args.output,
        args.student_name,
        args.student_id,
        args.student_email,
        args.github_url,
        args.figure_dir,
    )
    print(f"Report written to {args.output}; main-text word count = {count}")


if __name__ == "__main__":
    main()
