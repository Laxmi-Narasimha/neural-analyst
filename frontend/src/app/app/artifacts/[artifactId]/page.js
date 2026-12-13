'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { useParams } from 'next/navigation';
import { motion } from 'framer-motion';
import api from '@/lib/api';
import ChartArtifact from '@/components/ChartArtifact';
import { IconArrowRight, IconDownload, IconLoader, IconX } from '@/components/icons';
import styles from './page.module.css';

function safeJson(value) {
    try {
        return JSON.stringify(value, null, 2);
    } catch {
        return String(value);
    }
}

export default function ArtifactDetailPage() {
    const params = useParams();
    const artifactId = params?.artifactId;

    const [artifact, setArtifact] = useState(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState(null);

    const [rowsPage, setRowsPage] = useState(null);
    const [rowsLoading, setRowsLoading] = useState(false);
    const [rowsError, setRowsError] = useState(null);
    const [offset, setOffset] = useState(0);
    const [limit, setLimit] = useState(50);
    const [downloading, setDownloading] = useState(false);

    const artifactType = String(artifact?.artifact_type || '').toLowerCase();
    const isTable = artifactType === 'table';
    const isChart = artifactType === 'chart';

    const totalRows = useMemo(() => {
        const fromPage = rowsPage?.total_rows;
        if (fromPage != null && Number.isFinite(Number(fromPage))) return Number(fromPage);
        const fromPreview = artifact?.preview?.rows;
        if (fromPreview != null && Number.isFinite(Number(fromPreview))) return Number(fromPreview);
        return null;
    }, [artifact, rowsPage]);

    const pageStart = offset + 1;
    const pageEnd = offset + (rowsPage?.rows?.length || 0);
    const canPrev = offset > 0 && !rowsLoading;
    const canNext =
        !rowsLoading &&
        (totalRows == null ? (rowsPage?.rows?.length || 0) === limit : offset + limit < totalRows);

    const loadArtifact = useCallback(async () => {
        if (!artifactId) return;
        try {
            setLoading(true);
            setError(null);
            const res = await api.getArtifact(artifactId);
            setArtifact(res);
        } catch (e) {
            setError(e?.message || 'Failed to load artifact');
        } finally {
            setLoading(false);
        }
    }, [artifactId]);

    const loadRows = useCallback(
        async (nextOffset) => {
            if (!artifactId) return;
            try {
                setRowsLoading(true);
                setRowsError(null);
                const res = await api.getArtifactRows(artifactId, nextOffset, limit);
                setRowsPage(res);
                setOffset(nextOffset);
            } catch (e) {
                setRowsError(e?.message || 'Failed to load rows');
            } finally {
                setRowsLoading(false);
            }
        },
        [artifactId, limit]
    );

    useEffect(() => {
        loadArtifact();
    }, [loadArtifact]);

    useEffect(() => {
        if (!isTable) return;
        loadRows(0);
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [isTable, artifactId, limit]);

    const download = async () => {
        if (!artifactId) return;
        try {
            setDownloading(true);
            const blob = await api.downloadArtifactData(artifactId);
            const url = URL.createObjectURL(blob);

            const a = document.createElement('a');
            a.href = url;
            a.download = String(artifactId);
            document.body.appendChild(a);
            a.click();
            a.remove();

            setTimeout(() => URL.revokeObjectURL(url), 10_000);
        } catch (e) {
            setError(e?.message || 'Download failed');
        } finally {
            setDownloading(false);
        }
    };

    return (
        <div className={styles.page}>
            <div className={styles.header}>
                <Link href="/app/reports" className={styles.back}>
                    <IconArrowRight size={18} className={styles.backIcon} />
                    Reports
                </Link>

                <div className={styles.titleRow}>
                    <div>
                        <h1 className={styles.title}>Artifact</h1>
                        <p className={styles.subtitle}>{artifactId}</p>
                    </div>

                    <div className={styles.actions}>
                        <button className={styles.secondaryBtn} onClick={loadArtifact} disabled={loading} type="button">
                            {loading ? <IconLoader size={16} className={styles.spinning} /> : 'Refresh'}
                        </button>
                        <button className={styles.primaryBtn} onClick={download} disabled={downloading} type="button">
                            {downloading ? <IconLoader size={16} className={styles.spinning} /> : <IconDownload size={16} />}
                            Download
                        </button>
                    </div>
                </div>
            </div>

            {error ? (
                <motion.div className={styles.error} initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}>
                    <IconX size={18} />
                    {error}
                    <button className={styles.dismiss} onClick={() => setError(null)} type="button">
                        Dismiss
                    </button>
                </motion.div>
            ) : null}

            {loading ? (
                <div className={styles.loading}>
                    <IconLoader size={20} className={styles.spinning} />
                    Loading artifact...
                </div>
            ) : artifact ? (
                <>
                    <div className={styles.meta}>
                        <span className={styles.badge}>{artifact.artifact_type}</span>
                        {artifact.operator_name ? <span className={styles.badgeMuted}>{artifact.operator_name}</span> : null}
                        {artifact.dataset_id ? <span className={styles.badgeMuted}>dataset {artifact.dataset_id}</span> : null}
                    </div>

                    {isTable ? (
                        <div className={styles.section}>
                            <div className={styles.sectionHeader}>
                                <h2 className={styles.sectionTitle}>Rows</h2>
                                <div className={styles.pager}>
                                    <button
                                        className={styles.secondaryBtn}
                                        onClick={() => loadRows(Math.max(0, offset - limit))}
                                        disabled={!canPrev}
                                        type="button"
                                    >
                                        Prev
                                    </button>
                                    <button
                                        className={styles.secondaryBtn}
                                        onClick={() => loadRows(offset + limit)}
                                        disabled={!canNext}
                                        type="button"
                                    >
                                        Next
                                    </button>
                                    <input
                                        className={styles.input}
                                        style={{ maxWidth: 90 }}
                                        value={String(limit)}
                                        onChange={(e) => {
                                            const n = Number(String(e.target.value || '').trim());
                                            if (Number.isFinite(n) && n >= 1 && n <= 200) setLimit(n);
                                        }}
                                        inputMode="numeric"
                                        title="Page size (max 200)"
                                    />
                                </div>
                            </div>

                            {rowsError ? <div className={styles.muted}>{rowsError}</div> : null}
                            {rowsLoading ? (
                                <div className={styles.loading}>
                                    <IconLoader size={18} className={styles.spinning} />
                                    Loading rows...
                                </div>
                            ) : rowsPage?.rows?.length ? (
                                <>
                                    <div className={styles.muted}>
                                        Showing {pageStart.toLocaleString()}-{pageEnd.toLocaleString()}
                                        {totalRows != null ? ` of ${Number(totalRows).toLocaleString()}` : ''}
                                    </div>

                                    <div className={styles.tableWrap}>
                                        <table className={styles.table}>
                                            <thead>
                                                <tr>
                                                    {Object.keys(rowsPage.rows[0] || {}).map((k) => (
                                                        <th key={k}>{k}</th>
                                                    ))}
                                                </tr>
                                            </thead>
                                            <tbody>
                                                {rowsPage.rows.map((row, idx) => (
                                                    <tr key={`${offset}-${idx}`}>
                                                        {Object.keys(rowsPage.rows[0] || {}).map((k) => (
                                                            <td key={k}>{String(row?.[k] ?? '')}</td>
                                                        ))}
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                    </div>
                                </>
                            ) : (
                                <div className={styles.muted}>No rows returned.</div>
                            )}
                        </div>
                    ) : isChart ? (
                        <div className={styles.section}>
                            <h2 className={styles.sectionTitle}>Chart</h2>
                            <ChartArtifact artifact={artifact} />
                        </div>
                    ) : (
                        <div className={styles.section}>
                            <h2 className={styles.sectionTitle}>Preview</h2>
                            <pre className={styles.pre}>{safeJson(artifact.preview || {})}</pre>
                        </div>
                    )}
                </>
            ) : (
                <div className={styles.muted}>Artifact not found.</div>
            )}
        </div>
    );
}

