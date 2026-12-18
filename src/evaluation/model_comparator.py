'''Comparador de modelos'''
import os
import re
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np

from src.evaluation.inference import evaluate_model_on_test
from src.evaluation.two_stage_inference import evaluate_two_stage

# Métricas por amostra que podem ser filtradas para o teste comum
_PER_SAMPLE_KEYS = ["heatmap_losses", "roi_losses", "keypoint_losses", "total_losses"]
_PER_KEYPOINT_KEYS = ["keypoint_distances", "keypoint_distances_input", "stage1_distances"]
# Arrays com uma linha por amostra
_PER_SAMPLE_ARRAY_KEYS = ["gt_original", "pred_original", "original_size"]

_KEYPOINT_NAMES = ["C2", "C4"]
# Qui-quadrado com 2 graus de liberdade no quantil 95%: raio² da elipse de confiança
_CHI2_2DOF_95 = 5.991


class ModelComparator:
    """Compara modelos no conjunto de teste.

    Cada modelo é avaliado no próprio conjunto de teste (o df_test salvo na config).
    Como esses conjuntos podem diferir (protocolo de outro artigo, ou CSV alterado
    depois do treino), o comparador também calcula as métricas no TESTE COMUM:
    os frames presentes no teste de todos os modelos, que nenhum deles viu no treino.

    Use conjunto="comum" (padrão nos gráficos) para ranquear e conjunto="proprio"
    para o resultado de cada modelo no protocolo dele.
    """
    def __init__(self, dict_config):
        self.dict_config = dict_config
        self.n_models = len(dict_config.keys())
        self.results = {}
        self._load_results()
        self._check_test_sets()

    def _load_results(self):
        for model in self.dict_config:
            config = self.dict_config[model]

            # Two-stage: value is a tuple (config_stage1, config_stage2)
            if isinstance(config, tuple):
                config_stage1, config_stage2 = config
                root = config_stage1.checkpoint_dir
                pattern = re.compile(r"fold_([1-9])_best\.pth$")
                if os.path.exists(root):
                    for filename in os.listdir(root):
                        match = pattern.search(filename)
                        if match:
                            fold = match.group(1)
                            checkpoint_stage1 = os.path.join(root, filename)
                            # Stage 2 checkpoint uses same fold number
                            stage2_filename = f"fold_{fold}_best.pth"
                            checkpoint_stage2 = os.path.join(config_stage2.checkpoint_dir, stage2_filename)
                            if os.path.exists(checkpoint_stage2):
                                results = evaluate_two_stage(
                                    config_stage1, config_stage2,
                                    checkpoint_stage1, checkpoint_stage2,
                                    output_dir="", show_results=False
                                )
                                self.results[checkpoint_stage1] = results
            else:
                # Single-stage model
                root = config.checkpoint_dir
                pattern = re.compile(r"fold_([1-9])_best\.pth$")
                if os.path.exists(root):
                    for filename in os.listdir(root):
                        match = pattern.search(filename)
                        if match:
                            fold = match.group(1)
                            checkpoint_path = os.path.join(root, filename)
                            metrics_path = os.path.join(root, "metrics_results.json")
                            results = evaluate_model_on_test(
                                config, checkpoint_path, metrics_path,
                                fold_number = fold, output_dir="", show_results = False
                            )
                            self.results[checkpoint_path] = results

    # ------------------------------------------------------------------
    # Conjuntos de teste
    # ------------------------------------------------------------------

    def _check_test_sets(self):
        """Compara os conjuntos de teste e define o teste comum (interseção de frames)."""
        sets = {m: set(r.get("sample_ids", [])) for m, r in self.results.items()}
        if not sets or any(len(s) == 0 for s in sets.values()):
            print("⚠ Algum modelo não informa os frames de teste; o teste comum não pôde ser calculado.")
            self.common_ids = None
            return

        self.common_ids = set.intersection(*sets.values())
        all_equal = all(s == next(iter(sets.values())) for s in sets.values())

        patients_common = set()
        any_result = next(iter(self.results.values()))
        for sid, pid in zip(any_result["sample_ids"], any_result.get("patient_ids", [])):
            if sid in self.common_ids:
                patients_common.add(pid)

        rows = []
        for m, r in self.results.items():
            rows.append({
                "modelo": self.short_label(m),
                "frames_teste": len(sets[m]),
                "pacientes_teste": len(set(r.get("patient_ids", []))),
                "frames_no_comum": len(sets[m] & self.common_ids),
            })
        self.test_sets_summary = pd.DataFrame(rows)

        if all_equal:
            print(f"✓ Todos os modelos usam o mesmo conjunto de teste "
                  f"({len(self.common_ids)} frames, {len(patients_common)} pacientes).")
        else:
            print("⚠ Os conjuntos de teste são DIFERENTES entre os modelos.")
            print(f"  Teste comum (frames vistos no teste de todos): {len(self.common_ids)} frames, "
                  f"{len(patients_common)} pacientes.")
            print(self.test_sets_summary.to_string(index=False))

        self._check_common_ground_truth()

    def _check_common_ground_truth(self, tol_px: float = 0.5):
        """Avisa se o mesmo frame tem anotação diferente entre modelos (ex.: rótulo corrigido)."""
        if not self.common_ids:
            return
        reference = {}
        divergent = set()
        for r in self.results.values():
            gts = r.get("gt_original")
            if gts is None or len(gts) == 0:
                continue
            for sid, gt in zip(r["sample_ids"], gts):
                if sid not in self.common_ids:
                    continue
                if sid not in reference:
                    reference[sid] = gt
                elif np.abs(np.asarray(gt) - reference[sid]).max() > tol_px:
                    divergent.add(sid)
        if divergent:
            print(f"⚠ {len(divergent)} frames do teste comum têm anotações diferentes entre os modelos "
                  f"(provável correção de rótulos depois do treino). Ex.: {sorted(divergent)[:5]}")

    def get_results(self, model, conjunto="comum"):
        """Resultados de um modelo no conjunto pedido ("comum" ou "proprio")."""
        r = self.results[model]
        if conjunto == "proprio" or self.common_ids is None:
            return r
        if conjunto != "comum":
            raise ValueError("conjunto deve ser 'comum' ou 'proprio'")

        mask = np.array([sid in self.common_ids for sid in r["sample_ids"]], dtype=bool)
        filtered = dict(r)
        for key in _PER_SAMPLE_KEYS:
            if key in r and len(r[key]) == len(mask):
                filtered[key] = np.asarray(r[key])[mask]
        for key in _PER_KEYPOINT_KEYS:
            if key in r:
                filtered[key] = [np.asarray(d)[mask] for d in r[key]]
        for key in _PER_SAMPLE_ARRAY_KEYS:
            if key in r and len(r[key]) == len(mask):
                filtered[key] = np.asarray(r[key])[mask]
        filtered["sample_ids"] = [sid for sid, keep in zip(r["sample_ids"], mask) if keep]
        return filtered

    # ------------------------------------------------------------------
    # Métricas
    # ------------------------------------------------------------------

    def calculate_metrics(self, conjunto="ambos"):
        """Tabela de métricas. conjunto: "comum", "proprio" ou "ambos" (padrão).

        As distâncias estão em px da resolução original do frame.
        """
        if conjunto == "ambos":
            frames = []
            for c in ["comum", "proprio"]:
                df = self.calculate_metrics(c)
                df.index = pd.MultiIndex.from_product([[c], df.index], names=["conjunto", "modelo"])
                frames.append(df)
            return pd.concat(frames)

        rows = []
        for model in self.results:
            res = self.get_results(model, conjunto)
            row = {"n_frames": len(res["keypoint_distances"][0])}

            # Distância Euclidiana
            row["mean_distance_C2"] = res["keypoint_distances"][0].mean()
            row["median_distance_C2"] = np.median(res["keypoint_distances"][0])
            row["mean_distance_C4"] = res["keypoint_distances"][1].mean()
            row["median_distance_C4"] = np.median(res["keypoint_distances"][1])  # fixed: was C2

            # Loss Heatmap
            row["mean_heatmap_loss"] = res["heatmap_losses"].mean()
            row["median_heatmap_loss"] = np.median(res["heatmap_losses"])

            # Loss Roi
            row["mean_roi_loss"] = res["roi_losses"].mean()
            row["median_roi_loss"] = np.median(res["roi_losses"])

            # Loss Geral
            row["mean_total_loss"] = res["total_losses"].mean()
            row["median_total_loss"] = np.median(res["total_losses"])

            rows.append(row)

        dfMetrics = pd.DataFrame(rows)
        dfMetrics.index = self.results.keys()
        return dfMetrics

    def plot_boxplot_metrics(self, cols, conjunto="comum"):
        formatted_labels = [self.format_model_label(p) for p in self.results.keys()]
        results = {m: self.get_results(m, conjunto) for m in self.results}

        # Configurações de estilo
        box_color = '#A8DADC'      # Azul claro para a caixa
        median_color = '#E63946'   # Vermelho vibrante para a mediana
        whisker_color = '#457B9D'  # Azul escuro para os "bigodes"

        for col in cols:
            if col == "keypoint_distances":
                points_c2 = []
                points_c4 = []
                for model in self.results:
                    points_c2.append(results[model][col][0])
                    points_c4.append(results[model][col][1])

                fig, ax = plt.subplots(1, 2, figsize=(16, 4)) # Aumentei um pouco a altura para os labels longos
                data_list = [points_c2, points_c4]
                titles = [f"Distância Euclidiana - C2 (teste {conjunto})", f"Distância Euclidiana - C4 (teste {conjunto})"]
                for i, data in enumerate(data_list):
                    bp = ax[i].boxplot(data, labels=formatted_labels, vert=False, patch_artist=True)
                    for patch in bp['boxes']:
                        patch.set_facecolor(box_color)
                        patch.set_edgecolor(whisker_color)
                    for median in bp['medians']:
                        median.set(color=median_color, linewidth=2)
                    for whisker in bp['whiskers']:
                        whisker.set(color=whisker_color, linewidth=1.5, linestyle="--")

                    # Título e ajustes de eixos
                    ax[i].set_title(titles[i], fontsize=14)
                    ax[i].set_xlabel("Distância Euclidiana (px, resolução original)")
                    ax[i].tick_params(axis='y', labelsize=9) # ha='right' garante que o texto longo não sobreponha o gráfico
                    ax[i].grid(True, alpha=0.3)

                plt.tight_layout()
                plt.show()

            else:
                model_metric = []
                for model in self.results:
                    model_metric.append(results[model][col])

                plt.figure(figsize=(8, 4))
                bp = plt.boxplot(model_metric, labels=formatted_labels, vert=False, patch_artist=True)
                for patch in bp['boxes']:
                    patch.set_facecolor(box_color)
                    patch.set_edgecolor(whisker_color)
                for median in bp['medians']:
                    median.set(color=median_color, linewidth=2)
                for whisker in bp['whiskers']:
                    whisker.set(color=whisker_color, linewidth=1.5, linestyle="--")

                # Adicionando o grid com alpha baixo
                plt.grid(True, alpha=0.3)
                plt.title(f"Boxplot - {col} (teste {conjunto})", fontsize=14, pad=15)
                plt.xlabel("Valor da Métrica")
                plt.tight_layout()
                plt.show()
        return

    def percentage_correct_keypoints(self, model, threshold, conjunto="comum"):
        res = self.get_results(model, conjunto)
        distances_C2 = res["keypoint_distances"][0]
        distances_C4 = res["keypoint_distances"][1]
        certos_C2 = 0
        certos_C4 = 0
        for x in distances_C2:
            if x <= threshold:
                certos_C2 += 1
        for x in distances_C4:
            if x <= threshold:
                certos_C4 += 1
        return certos_C2/len(distances_C2), certos_C4/len(distances_C4)

    def plot_percentage_correct_keypoint(self, threshold_min = 0.0, threshold_max = 20.0, conjunto="comum"):
        # Calculando Porcentagens
        dict_percentage_C2 = {model: [] for model in self.results.keys()}
        dict_percentage_C4 = {model: [] for model in self.results.keys()}
        threshold_list = np.arange(threshold_min, threshold_max, 0.1)
        for threshold in threshold_list:
            for model in self.results:
                perc_C2, perc_C4 = self.percentage_correct_keypoints(model, threshold, conjunto)
                dict_percentage_C2[model].append(perc_C2)
                dict_percentage_C4[model].append(perc_C4)

        # Visualizando Porcentagens
        fig, ax = plt.subplots(2,1, figsize = (8,6))
        cmap = plt.get_cmap('tab10')
        data_list = [dict_percentage_C2, dict_percentage_C4]
        titles = [f"Percentual de Pontos Corretos - C2 (teste {conjunto})", f"Percentual de Pontos Corretos - C4 (teste {conjunto})"]
        for i, data in enumerate(data_list):
            for idx, model in enumerate(self.results):
                ax[i].plot(
                    threshold_list,
                    data[model],
                    label=self.format_model_label(model), # Sua função de label bonita
                    color=cmap(idx),
                    linewidth=2
                )
            # Estilização do Gráfico
            ax[i].set_title(titles[i], fontsize=12)
            ax[i].set_xlabel("Limiar de Erro (px, resolução original)")
            ax[i].set_ylabel("Porcentagem de Acerto (%)")
            ax[i].set_ylim(-0.05, 1.05) # Garante que o eixo Y vá de 0 a 100%
            ax[i].grid(True, alpha=0.3)

            # Legenda fora do gráfico para não tampar as linhas
            ax[i].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)

        plt.tight_layout()
        plt.show()
        return

    # ------------------------------------------------------------------
    # Erro por eixo
    # ------------------------------------------------------------------

    def axis_errors(self, model, conjunto="comum", ref_size=(1024, 1024), referencial="imagem"):
        """Erro com sinal por keypoint: lista com um array (N, 2) por keypoint.

        ref_size: (largura, altura) da resolução de referência. O erro de cada frame
            é escalado de (largura, altura) original para ref_size, eixo a eixo, para
            que frames de resoluções diferentes fiquem na mesma escala de pixel.
            None mantém os px da resolução original de cada frame.
        referencial:
            "imagem": colunas (dx, dy) = predição - anotação; dy > 0 é predição abaixo.
            "coluna": colunas (transversal, longitudinal), projetando o erro na reta
                C2→C4 da anotação; "longitudinal" > 0 é predição deslocada em direção à C4,
                "transversal" > 0 é à direita da reta quando a coluna está na vertical.
        """
        res = self.get_results(model, conjunto)
        if "pred_original" not in res:
            raise KeyError("Resultados sem 'pred_original': reavalie os modelos com a versão "
                           "atual de evaluation.py / two_stage_inference.py.")
        pred = np.asarray(res["pred_original"], dtype=np.float64)   # (N, K, 2)
        gt = np.asarray(res["gt_original"], dtype=np.float64)       # (N, K, 2)

        if ref_size is not None:
            factor = np.asarray(ref_size, dtype=np.float64) / np.asarray(res["original_size"], dtype=np.float64)
            pred = pred * factor[:, None, :]
            gt = gt * factor[:, None, :]
        err = pred - gt

        if referencial == "coluna":
            axis = gt[:, 1, :] - gt[:, 0, :]                          # C2 → C4
            u = axis / np.linalg.norm(axis, axis=1, keepdims=True)
            n = np.stack([u[:, 1], -u[:, 0]], axis=1)               # u girado 90°
            err = np.stack([(err * n[:, None, :]).sum(-1),
                            (err * u[:, None, :]).sum(-1)], axis=-1)
        elif referencial != "imagem":
            raise ValueError("referencial deve ser 'imagem' ou 'coluna'")

        return [err[:, k, :] for k in range(err.shape[1])]

    @staticmethod
    def _axis_names(referencial):
        return ("x", "y") if referencial == "imagem" else ("transversal", "longitudinal")

    @staticmethod
    def _unit(ref_size):
        return "px, resolução original" if ref_size is None else f"px em {ref_size[0]}×{ref_size[1]}"

    def axis_error_table(self, conjunto="comum", ref_size=(1024, 1024), referencial="imagem"):
        """Viés, desvio-padrão e erro absoluto médio por eixo, por modelo e keypoint."""
        a, b = self._axis_names(referencial)
        rows = []
        for model in self.results:
            for k, err in enumerate(self.axis_errors(model, conjunto, ref_size, referencial)):
                mae = np.abs(err).mean(axis=0)
                rows.append({
                    "modelo": self.short_label(model),
                    "keypoint": _KEYPOINT_NAMES[k] if k < len(_KEYPOINT_NAMES) else f"K{k}",
                    "n_frames": len(err),
                    f"vies_{a}": err[:, 0].mean(),
                    f"vies_{b}": err[:, 1].mean(),
                    f"std_{a}": err[:, 0].std(ddof=1),
                    f"std_{b}": err[:, 1].std(ddof=1),
                    f"mae_{a}": mae[0],
                    f"mae_{b}": mae[1],
                    f"mediana_abs_{a}": np.median(np.abs(err[:, 0])),
                    f"mediana_abs_{b}": np.median(np.abs(err[:, 1])),
                    f"razao_mae_{b}/{a}": mae[1] / mae[0] if mae[0] > 0 else np.nan,
                    "eixo_dominante": b if mae[1] > mae[0] else a,
                })
        return pd.DataFrame(rows).set_index(["modelo", "keypoint"])

    @staticmethod
    def _covariance_ellipse(err, color, ax):
        """Elipse que contém ~95% de uma normal 2D ajustada aos erros."""
        if len(err) < 3:
            return
        mean = err.mean(axis=0)
        vals, vecs = np.linalg.eigh(np.cov(err, rowvar=False))
        vals = np.clip(vals, 0, None)
        width, height = 2 * np.sqrt(_CHI2_2DOF_95 * vals)           # eixos (ordem crescente)
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))       # direção do 1º eixo
        ax.add_patch(Ellipse(mean, width, height, angle=angle, fill=False,
                             edgecolor=color, linewidth=2))
        ax.plot(*mean, marker="X", color=color, markersize=9, markeredgecolor="black", zorder=5)

    @staticmethod
    def compact_label(path):
        """Rótulo curto de duas linhas (arquitetura / loss + detalhes) para eixos pequenos."""
        parts = [l.split(": ", 1)[-1] for l in ModelComparator.format_model_label(path).strip().split("\n")]
        return parts[0] + "\n" + " | ".join(parts[1:])

    def _draw_error_cloud(self, ax, errors, models, axis_names, unit, lim, thresholds, title):
        """Nuvem de erros de um keypoint: pontos, círculos de limiar, elipse de 95% e viés."""
        cmap = plt.get_cmap("tab10")
        for t in thresholds:
            ax.add_patch(Circle((0, 0), t, fill=False, linestyle=":", color="gray", linewidth=0.8))
            ax.annotate(f"{t}px", (t * 0.7071, -t * 0.7071), color="gray", fontsize=7)
        ax.axhline(0, color="gray", linewidth=0.6)
        ax.axvline(0, color="gray", linewidth=0.6)
        n_out = 0
        for i, m in enumerate(models):
            err = errors[m]
            color = cmap(i % 10)
            ax.scatter(err[:, 0], err[:, 1], s=5, alpha=0.3, color=color, linewidths=0)
            self._covariance_ellipse(err, color, ax)
            n_out += int((np.abs(err) > lim).any(axis=1).sum())
        ax.set_xlim(-lim, lim)
        ax.set_ylim(lim, -lim)          # invertido: como na imagem
        ax.set_aspect("equal")
        ax.set_xlabel(f"erro {axis_names[0]} ({unit})", fontsize=8)
        ax.set_ylabel(f"erro {axis_names[1]} ({unit})", fontsize=8)
        ax.tick_params(labelsize=7)
        fora = f"\n{n_out} pontos fora do quadro" if n_out else ""
        ax.set_title(title + fora, fontsize=10)
        ax.grid(True, alpha=0.2)

    def _draw_axis_boxplot(self, ax, errors, models, axis_names, unit, xmax, title):
        """|erro| de cada eixo, lado a lado por modelo (primeiro modelo no topo)."""
        cmap = plt.get_cmap("tab10")
        axis_colors = ["#457B9D", "#E9A23B"]
        data, positions, colors = [], [], []
        for i, m in enumerate(models):
            base = (len(models) - 1 - i) * 1.6
            for j, offset in enumerate([0.3, -0.3]):
                data.append(np.abs(errors[m][:, j]))
                positions.append(base + offset)
                colors.append(axis_colors[j])
        bp = ax.boxplot(data, positions=positions, vert=False, patch_artist=True, widths=0.5,
                        flierprops={"markersize": 2, "alpha": 0.4})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.8)
        for median in bp["medians"]:
            median.set(color="black", linewidth=1.2)
        ax.set_yticks([(len(models) - 1 - i) * 1.6 for i in range(len(models))])
        ax.set_yticklabels([self.compact_label(m) for m in models], fontsize=7)
        for i, tick in enumerate(ax.get_yticklabels()):
            tick.set_color(cmap(i % 10))         # mesma cor do modelo na nuvem
        ax.set_xlim(0, xmax)
        ax.set_xlabel(f"|erro| ({unit})", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(title, fontsize=10)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.8) for c in axis_colors],
                  labels=[f"|{n}|" for n in axis_names], loc="lower right", fontsize=7)
        ax.grid(True, axis="x", alpha=0.3)

    def plot_axis_errors(self, conjunto="comum", ref_size=(1024, 1024), keypoints=None,
                         thresholds=(5, 10, 20), limite_percentil=99, figsize=(13, 9)):
        """Um painel por keypoint com o erro nos dois referenciais lado a lado.

        Colunas: referencial da imagem (x, y) | referencial da coluna (transversal,
        longitudinal em relação à reta C2→C4 da anotação).
        Linha de cima: nuvem de erros — cada ponto é um frame, a anotação fica na origem;
        círculos nos limiares de `thresholds` (px), elipse de covariância de 95% e "X" no
        erro médio (viés) de cada modelo. O eixo vertical segue a imagem (predição abaixo
        da anotação aparece abaixo; na coluna, deslocada em direção à C4).
        Linha de baixo: |erro| de cada eixo por modelo.
        As duas nuvens e os dois boxplots usam a mesma escala, para comparar os referenciais.
        Os limites cobrem o percentil `limite_percentil` dos erros.
        """
        models = list(self.results)
        refs = ["imagem", "coluna"]
        errors = {ref: {m: self.axis_errors(m, conjunto, ref_size, ref) for m in models} for ref in refs}
        n_kpts = len(errors["imagem"][models[0]])
        keypoints = range(n_kpts) if keypoints is None else keypoints
        unit = self._unit(ref_size)
        cmap = plt.get_cmap("tab10")

        for k in keypoints:
            name = _KEYPOINT_NAMES[k] if k < len(_KEYPOINT_NAMES) else f"K{k}"
            err_k = {ref: {m: errors[ref][m][k] for m in models} for ref in refs}
            all_err = np.concatenate([e for ref in refs for e in err_k[ref].values()])
            lim = max(np.percentile(np.abs(all_err), limite_percentil), max(thresholds)) * 1.1

            fig, axes = plt.subplots(2, 2, figsize=figsize,
                                     gridspec_kw={"height_ratios": [1.35, 1]})
            for col, ref in enumerate(refs):
                axis_names = self._axis_names(ref)
                ref_name = "imagem (x, y)" if ref == "imagem" else "coluna (reta C2→C4)"
                self._draw_error_cloud(axes[0, col], err_k[ref], models, axis_names, unit, lim,
                                       thresholds, f"Referencial da {ref_name}")
                self._draw_axis_boxplot(axes[1, col], err_k[ref], models, axis_names, unit, lim,
                                        f"|erro| por eixo — {ref_name}")

            handles = [Line2D([], [], color=cmap(i % 10), marker="o", linewidth=2,
                              label=self.short_label(m)) for i, m in enumerate(models)]
            handles.append(Line2D([], [], color="gray", marker="X", linestyle="none",
                                  markeredgecolor="black", label="erro médio (viés)"))
            fig.suptitle(f"Erro por eixo — {name} (teste {conjunto})", fontsize=13)
            fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 3), fontsize=8)
            plt.tight_layout(rect=(0, 0.06, 1, 0.97))
            plt.show()

    @classmethod
    def short_label(cls, path):
        """Rótulo de uma linha (arquitetura + detalhes) para tabelas."""
        return " | ".join(l.split(": ", 1)[-1] for l in cls.format_model_label(path).strip().split("\n"))

    @staticmethod
    def format_model_label(path):
        # Detecta modelos dois estágios pelo nome do arquivo de checkpoint Stage 1
        normalized = path.replace('\\', '/')
        if 'GlobalStageWrapper' in normalized or 'LocalStageWrapper' in normalized or 'TwoStage' in normalized:
            # Extrai fold do nome do arquivo
            match = re.search(r'fold_(\d+)_best', normalized)
            fold_str = f" - Fold {match.group(1)}" if match else ""
            return f"Architecture: Two-Stage ResNet\nLoss: —\nModel Details: Dois Estágios{fold_str}\n"

        # Limpar e quebrar o caminho (modelo single-stage)
        if 'model_weights/' in normalized:      # aceita caminho relativo ou absoluto
            normalized = normalized.split('model_weights/', 1)[1]
        clean_path = normalized.replace('.pth', '')
        parts = clean_path.split('/')

        # Extrair componentes (ex: UNet_ImageNet)
        arch = parts[0].replace('_', ' ')

        # Detalhes do treino (ex: FocalMSEMaskedLoss_200ep)
        details = parts[1].split('_')
        loss = details[0].replace('Loss', ' Loss')
        epochs = details[1]

        # Se houver largura (ex: 32W)
        width = ""
        if len(details) > 2:
            width = f", Width {details[2].replace('W', '')}"

        # 2. Montar a string com quebras de linha (\n)
        label = (
            f"Architecture: {arch}\n"
            f"Loss: {loss}\n"
            f"Model Details: {epochs}{width}\n"
            #f"Model ID: {path}" # Mantendo o ID original para referência
        )
        return label
