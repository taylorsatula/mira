/*
  Memories page controller. Lists and mutates memories through
  MiraAPIClient.actions.executeAction('memory', …) — 'delete', 'bulk_delete'
  and 'create' — with a 50-row offset cursor behind a "load more" button, a
  debounced search, client-side filters and sort over the loaded page, and a
  selection set for bulk delete. The action names and their argument shapes
  are the server's: a rename there fails inside a handler and renders as an
  error row, not at load.
*/
document.addEventListener('DOMContentLoaded', () => {
    const miraAPI = new MiraAPIClient();

    // Auth loss: '/' re-mints the single-user session.
    miraAPI.auth.onAuthChange((event) => {
        if (event.type === 'logout') {
            window.location.href = '/';
        }
    });

    // State and elements
    const listEl = document.getElementById('memory-list');
    const memCountEl = document.getElementById('mem-count');
    const loadMoreBtn = document.getElementById('btn-load-more');
    const refreshBtn = document.getElementById('btn-refresh');
    const bulkDeleteBtn = document.getElementById('btn-bulk-delete');
    const selectAllCb = document.getElementById('cb-select-all');
    const searchInput = document.getElementById('search');
    const loadingRow = document.getElementById('loading-row');
    const emptyRow = document.getElementById('empty-row');
    const errorRow = document.getElementById('error-row');
    const addText = document.getElementById('add-text');
    const addImportance = document.getElementById('add-importance');
    const addSaveBtn = document.getElementById('btn-add-save');
    const addClearBtn = document.getElementById('btn-add-clear');
    const sortOrderSelect = document.getElementById('sort-order');
    const minImportanceInput = document.getElementById('filter-min-importance');
    const minImportanceValue = document.getElementById('filter-min-importance-value');
    const expirationSelect = document.getElementById('filter-expiration');
    const linksSelect = document.getElementById('filter-links');
    const metaToggleInputs = Array.from(document.querySelectorAll('.meta-toggle'));

    let paging = { limit: 50, offset: 0, hasMore: false };
    let currentSearch = '';
    let selected = new Set();
    let loadedItems = [];
    let visibleItemIds = [];
    let lastVisibleCount = 0;
    let lastTotalCount = 0;

    const initialMinImportance = minImportanceInput ? Number(minImportanceInput.value) : 0;
    let filters = {
        minImportance: Number.isFinite(initialMinImportance) ? initialMinImportance : 0,
        expiration: expirationSelect ? expirationSelect.value : 'all',
        links: linksSelect ? linksSelect.value : 'all'
    };
    let sortOrder = sortOrderSelect ? sortOrderSelect.value : 'importance_desc';
    let activeMetaFields = new Set();

    function initializeActiveMetaFields() {
        if (metaToggleInputs.length) {
            activeMetaFields = new Set(metaToggleInputs.filter(cb => cb.checked).map(cb => cb.value));
        } else {
            activeMetaFields = new Set(['created_at', 'last_accessed', 'expires_at', 'access_count', 'inbound_links', 'outbound_links']);
        }
    }

    initializeActiveMetaFields();
    if (minImportanceValue) {
        minImportanceValue.textContent = filters.minImportance.toFixed(2);
    }

    function setLoading(isLoading) {
        if (isLoading) {
            loadingRow.classList.remove('hidden');
        } else {
            loadingRow.classList.add('hidden');
        }
    }

    function setError(message) {
        if (!message) {
            errorRow.classList.add('hidden');
            errorRow.querySelector('.memory-text').textContent = '';
        } else {
            errorRow.classList.remove('hidden');
            errorRow.querySelector('.memory-text').textContent = message;
        }
    }

    function updateCounters(visibleCount, totalCount, hasMore, visibleIds = []) {
        if (memCountEl) {
            const visibleLabel = `${visibleCount} item${visibleCount === 1 ? '' : 's'}`;
            if (totalCount > visibleCount) {
                memCountEl.textContent = `${visibleLabel} of ${totalCount} loaded`;
            } else {
                memCountEl.textContent = visibleLabel;
            }
        }

        if (loadMoreBtn) {
            loadMoreBtn.classList.toggle('hidden', !hasMore);
        }

        if (bulkDeleteBtn) {
            bulkDeleteBtn.disabled = selected.size === 0;
        }

        if (selectAllCb) {
            if (!visibleIds.length) {
                selectAllCb.checked = false;
                selectAllCb.indeterminate = false;
            } else {
                let selectedVisibleCount = 0;
                visibleIds.forEach(id => {
                    if (selected.has(id)) selectedVisibleCount += 1;
                });
                if (selectedVisibleCount === visibleIds.length) {
                    selectAllCb.checked = true;
                    selectAllCb.indeterminate = false;
                } else if (selectedVisibleCount === 0) {
                    selectAllCb.checked = false;
                    selectAllCb.indeterminate = false;
                } else {
                    selectAllCb.checked = false;
                    selectAllCb.indeterminate = true;
                }
            }
        }
    }

    function formatDateTime(value) {
        if (!value) return null;
        const date = new Date(value);
        if (Number.isNaN(date.getTime())) return null;
        return date.toLocaleString(undefined, {
            year: 'numeric',
            month: 'short',
            day: '2-digit',
            hour: '2-digit',
            minute: '2-digit'
        });
    }

    function formatNumber(value) {
        if (value === null || value === undefined) return null;
        const numeric = Number(value);
        if (!Number.isFinite(numeric)) return null;
        return numeric.toLocaleString();
    }

    // Memory rows from GET /v1/api/data?type=memories carry inbound_links /
    // outbound_links as arrays of {uuid, type, reasoning, created_at}.
    function normalizeMemory(item) {
        return {
            ...item,
            inbound_link_count: item.inbound_links.length,
            outbound_link_count: item.outbound_links.length
        };
    }

    const metadataFieldConfig = {
        created_at: { label: 'Created', getValue: (m) => formatDateTime(m.created_at) },
        last_accessed: { label: 'Last accessed', getValue: (m) => formatDateTime(m.last_accessed) },
        expires_at: { label: 'Expires', getValue: (m) => formatDateTime(m.expires_at) },
        access_count: { label: 'Accesses', getValue: (m) => formatNumber(m.access_count) },
        inbound_links: { label: 'Inbound links', getValue: (m) => formatNumber(m.inbound_link_count) },
        outbound_links: { label: 'Outbound links', getValue: (m) => formatNumber(m.outbound_link_count) }
    };
    const metadataFieldOrder = ['created_at', 'last_accessed', 'expires_at', 'access_count', 'inbound_links', 'outbound_links'];

    function applyFilters(items) {
        return items.filter(m => {
            const importance = Number(m.importance_score ?? 0);
            if (importance < filters.minImportance) {
                return false;
            }
            if (filters.expiration === 'has' && !m.expires_at) {
                return false;
            }
            if (filters.expiration === 'none' && m.expires_at) {
                return false;
            }

            const inboundCount = Number(m.inbound_link_count ?? 0);
            const outboundCount = Number(m.outbound_link_count ?? 0);
            const totalLinks = inboundCount + outboundCount;
            if (filters.links === 'with' && totalLinks === 0) {
                return false;
            }
            if (filters.links === 'without' && totalLinks > 0) {
                return false;
            }
            return true;
        });
    }

    function toTimestamp(value) {
        if (!value) return null;
        const time = new Date(value).getTime();
        return Number.isNaN(time) ? null : time;
    }

    function normalizeForSort(value, direction) {
        if (value === null || value === undefined || Number.isNaN(value)) {
            return direction === 'asc' ? Number.POSITIVE_INFINITY : Number.NEGATIVE_INFINITY;
        }
        return value;
    }

    function applySort(items) {
        const sorted = [...items];
        const direction = sortOrder.endsWith('_asc') ? 'asc' : 'desc';
        const fieldKey = sortOrder.replace(/_(asc|desc)$/, '');

        sorted.sort((a, b) => {
            let aValue;
            let bValue;
            switch (fieldKey) {
                case 'importance':
                    aValue = Number(a.importance_score ?? 0);
                    bValue = Number(b.importance_score ?? 0);
                    break;
                case 'created':
                    aValue = toTimestamp(a.created_at);
                    bValue = toTimestamp(b.created_at);
                    break;
                case 'last_accessed':
                    aValue = toTimestamp(a.last_accessed);
                    bValue = toTimestamp(b.last_accessed);
                    break;
                default:
                    aValue = Number(a.importance_score ?? 0);
                    bValue = Number(b.importance_score ?? 0);
                    break;
            }
            aValue = normalizeForSort(aValue, direction);
            bValue = normalizeForSort(bValue, direction);
            return direction === 'asc' ? aValue - bValue : bValue - aValue;
        });

        return sorted;
    }

    function escapeAttr(value) {
        return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
    }

    function renderList(items) {
        if (!listEl) return;
        listEl.innerHTML = '';
        const frag = document.createDocumentFragment();

        items.forEach(m => {
            const li = document.createElement('li');
            li.innerHTML = `
                <label style="display:flex;align-items:flex-start;gap:10px;flex:1;">
                    <input type="checkbox" class="mem-select" data-id="${escapeAttr(m.id)}">
                    <div class="memory-details">
                        <span class="memory-text"></span>
                        <div class="memory-meta hidden"></div>
                        <div class="memory-links hidden"></div>
                    </div>
                </label>
                <div class="memory-actions">
                    <span class="muted">imp: ${(Number(m.importance_score) || 0).toFixed(2)}</span>
                    <button type="button" title="Delete" class="indicator red active delete-memory" data-id="${escapeAttr(m.id)}"><img src="/assets/images/icons/x.png?v=ui-20261204" alt="Delete"></button>
                </div>
            `;

            const textEl = li.querySelector('.memory-text');
            if (textEl) {
                textEl.textContent = m.text || '(empty)';
            }

            const metaEl = li.querySelector('.memory-meta');
            if (metaEl) {
                metaEl.innerHTML = '';
                const metaEntries = [];
                metadataFieldOrder.forEach(fieldKey => {
                    if (!activeMetaFields.has(fieldKey)) return;
                    const config = metadataFieldConfig[fieldKey];
                    if (!config) return;
                    const value = config.getValue(m);
                    if (value === null || value === undefined || value === '') return;
                    metaEntries.push({ label: config.label, value });
                });

                if (metaEntries.length === 0) {
                    metaEl.remove();
                } else {
                    metaEl.classList.remove('hidden');
                    metaEntries.forEach(({ label, value }) => {
                        const itemEl = document.createElement('span');
                        itemEl.className = 'memory-meta-item';

                        const labelEl = document.createElement('span');
                        labelEl.className = 'memory-meta-label';
                        labelEl.textContent = `${label}:`;

                        const valueEl = document.createElement('span');
                        valueEl.textContent = value;

                        itemEl.appendChild(labelEl);
                        itemEl.appendChild(valueEl);
                        metaEl.appendChild(itemEl);
                    });
                }
            }

            const linksContainer = li.querySelector('.memory-links');
            if (linksContainer) {
                linksContainer.innerHTML = '';
                const linkGroups = [];

                if (m.inbound_links.length) {
                    linkGroups.push({ label: 'Inbound', items: m.inbound_links });
                }
                if (m.outbound_links.length) {
                    linkGroups.push({ label: 'Outbound', items: m.outbound_links });
                }

                if (linkGroups.length) {
                    linksContainer.classList.remove('hidden');
                    linkGroups.forEach(group => {
                        const groupEl = document.createElement('div');
                        groupEl.className = 'memory-links-group';

                        const labelEl = document.createElement('span');
                        labelEl.className = 'memory-links-label';
                        labelEl.textContent = `${group.label} (${group.items.length})`;
                        groupEl.appendChild(labelEl);

                        const listElLinks = document.createElement('ul');
                        listElLinks.className = 'memory-links-list';
                        group.items.forEach(({ uuid, type }) => {
                            const itemEl = document.createElement('li');
                            const codeEl = document.createElement('code');
                            codeEl.textContent = uuid;
                            const typeEl = document.createElement('span');
                            typeEl.className = 'muted';
                            typeEl.textContent = `(${type})`;
                            itemEl.append(codeEl, ' ', typeEl);
                            listElLinks.appendChild(itemEl);
                        });
                        groupEl.appendChild(listElLinks);

                        linksContainer.appendChild(groupEl);
                    });
                } else {
                    linksContainer.remove();
                }
            }

            const checkbox = li.querySelector('.mem-select');
            if (checkbox) {
                const id = checkbox.getAttribute('data-id');
                if (id) {
                    checkbox.checked = selected.has(id);
                }
            }

            frag.appendChild(li);
        });

        listEl.appendChild(frag);
    }

    function renderView() {
        const filtered = applyFilters(loadedItems);
        const sorted = applySort(filtered);
        visibleItemIds = sorted
            .map(item => item.id)
            .filter(id => typeof id === 'string' && id.length > 0);
        lastVisibleCount = sorted.length;
        lastTotalCount = loadedItems.length;

        renderList(sorted);

        if (emptyRow) {
            if (loadedItems.length === 0) {
                emptyRow.classList.remove('hidden');
                const textEl = emptyRow.querySelector('.memory-text');
                if (textEl) textEl.textContent = 'No memories yet';
            } else if (sorted.length === 0) {
                emptyRow.classList.remove('hidden');
                const textEl = emptyRow.querySelector('.memory-text');
                if (textEl) textEl.textContent = 'No memories match current filters';
            } else {
                emptyRow.classList.add('hidden');
            }
        }

        updateCounters(lastVisibleCount, lastTotalCount, paging.hasMore, visibleItemIds);
    }

    function refreshSelectionUI() {
        updateCounters(lastVisibleCount, lastTotalCount, paging.hasMore, visibleItemIds);
    }

    async function fetchMemories({ append = false } = {}) {
        setError('');
        setLoading(true);
        try {
            const params = { limit: paging.limit, offset: append ? paging.offset : 0 };
            if (currentSearch) params.search = currentSearch;
            const data = await miraAPI.data.getData('memories', params);
            const items = data.memories.map(normalizeMemory);
            if (!append) {
                selected.clear();
                loadedItems = items;
            } else {
                const existingIds = new Set(loadedItems.map(item => item.id));
                items.forEach(item => {
                    if (!existingIds.has(item.id)) {
                        loadedItems.push(item);
                        existingIds.add(item.id);
                    }
                });
            }

            // The memories payload carries its own paging block under data.meta.
            paging.hasMore = data.meta.has_more;
            paging.offset = data.meta.has_more ? data.meta.next_offset : 0;

            renderView();
        } catch (e) {
            console.error('Failed to load memories:', e);
            setError(`Failed to load memories: ${e.message}`);
        } finally {
            setLoading(false);
        }
    }

    // Events: delegated actions
    document.getElementById('memories').addEventListener('click', async (e) => {
        const delBtn = e.target.closest('.delete-memory');
        if (delBtn) {
            e.preventDefault();
            const id = delBtn.getAttribute('data-id');
            if (!id) return;
            if (!confirm('Delete this memory?')) return;
            try {
                await miraAPI.actions.executeAction('memory', 'delete', { id });
                await fetchMemories({ append: false });
            } catch (err) {
                console.error('Delete failed:', err);
                alert(`Failed to delete memory: ${err.message}`);
            }
            return;
        }

        const cb = e.target.closest('.mem-select');
        if (cb) {
            const id = cb.getAttribute('data-id');
            if (!id) return;
            if (cb.checked) {
                selected.add(id);
            } else {
                selected.delete(id);
            }
            refreshSelectionUI();
        }
    });

    // Bulk select
    selectAllCb.addEventListener('change', () => {
        const cbs = listEl.querySelectorAll('.mem-select');
        selected.clear();
        cbs.forEach(cb => {
            const id = cb.getAttribute('data-id');
            if (!id) return;
            cb.checked = selectAllCb.checked;
            if (cb.checked) selected.add(id);
        });
        refreshSelectionUI();
    });

    // Bulk delete
    bulkDeleteBtn.addEventListener('click', async () => {
        if (selected.size === 0) return;
        if (!confirm(`Delete ${selected.size} selected memor${selected.size === 1 ? 'y' : 'ies'}?`)) return;
        try {
            await miraAPI.actions.executeAction('memory', 'bulk_delete', { ids: Array.from(selected) });
            await fetchMemories({ append: false });
        } catch (e) {
            console.error('Bulk delete failed:', e);
            alert(`Failed to delete selected: ${e.message}`);
        }
    });

    // Load more
    loadMoreBtn.addEventListener('click', () => {
        if (!paging.hasMore) return;
        fetchMemories({ append: true });
    });

    // Refresh
    refreshBtn.addEventListener('click', () => {
        paging.offset = 0;
        paging.hasMore = false;
        selected.clear();
        refreshSelectionUI();
        fetchMemories({ append: false });
    });

    // Search (debounced)
    let searchTimer = null;
    searchInput.addEventListener('input', () => {
        const val = (searchInput.value || '').trim();
        currentSearch = val;
        if (searchTimer) clearTimeout(searchTimer);
        searchTimer = setTimeout(() => {
            paging.offset = 0; paging.hasMore = false;
            fetchMemories({ append: false });
        }, 300);
    });

    if (sortOrderSelect) {
        sortOrderSelect.addEventListener('change', () => {
            sortOrder = sortOrderSelect.value;
            renderView();
        });
    }

    if (minImportanceInput) {
        const updateMinImportance = () => {
            const value = Number(minImportanceInput.value);
            filters.minImportance = Number.isFinite(value) ? value : 0;
            if (minImportanceValue) {
                minImportanceValue.textContent = filters.minImportance.toFixed(2);
            }
            renderView();
        };
        minImportanceInput.addEventListener('input', updateMinImportance);
        minImportanceInput.addEventListener('change', updateMinImportance);
    }

    if (expirationSelect) {
        expirationSelect.addEventListener('change', () => {
            filters.expiration = expirationSelect.value;
            renderView();
        });
    }

    if (linksSelect) {
        linksSelect.addEventListener('change', () => {
            filters.links = linksSelect.value;
            renderView();
        });
    }

    metaToggleInputs.forEach(cb => {
        cb.addEventListener('change', () => {
            if (cb.checked) {
                activeMetaFields.add(cb.value);
            } else {
                activeMetaFields.delete(cb.value);
            }
            renderView();
        });
    });

    // Add new memory
    addSaveBtn.addEventListener('click', async () => {
        const content = (addText.value || '').trim();
        const importance = Number(addImportance.value || 0.5);
        if (!content) return;
        try {
            await miraAPI.actions.executeAction('memory', 'create', { content, importance });
            addText.value = '';
            await fetchMemories({ append: false });
        } catch (e) {
            console.error('Create failed:', e);
            alert(`Failed to create memory: ${e.message}`);
        }
    });
    addClearBtn.addEventListener('click', () => { addText.value = ''; });

    // Initial load
    fetchMemories({ append: false });
});
