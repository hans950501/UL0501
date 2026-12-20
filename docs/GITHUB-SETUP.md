# GitHub 設定（公開倉庫 hans950501/UL0501）

檔案放進倉庫不會自動打開設定。由維護者照順序做，讀回結果後才填日期。

| 順序 | 設定 | 確認日期 |
| --- | --- | --- |
| 1 | 私下漏洞回報 | 2026-12-21（`enabled: true`） |
| 2 | 標籤 | 2026-12-21（9 個新增，原有 12 個保留） |
| 3 | Actions 唯讀權限 | 2026-12-21（`read`，不能核准 PR） |
| 4 | 密碼掃描、推送攔截、Dependabot 警示 | 2026-12-21（三項皆開；Dependabot security updates 未開） |
| 5 | 主分支規則 | 2026-12-21（Ruleset `30055751`，負向驗證見下） |

**負向驗證（2026-12-21，一次性 PR #6，已關閉、分支已刪，`main` 未變動）**
- `final-gate` 失敗時以 squash 合併：HTTP 405 `Required status check "final-gate" is failing.`
- 以 merge commit 合併：HTTP 405 `Merge commits are not allowed on this repository.`

**尚未決定**：倉庫層級的合併方式仍三種全開（規則集已限制 `main` 只能 squash）；合併後自動刪除分支未開。

倉庫已公開：`git log --format='%an <%ae>' | sort -u` 列出的作者名稱和信箱都是公開的。

## 1. 私下漏洞回報
沒開之前，SECURITY.md 的連結不能用。
```sh
gh api -X PUT repos/hans950501/UL0501/private-vulnerability-reporting
gh api repos/hans950501/UL0501/private-vulnerability-reporting
```

## 2. 標籤
表單只會加上已存在的標籤。已經有的標籤會顯示錯誤並保持原樣（不刪除既有的 `bug`、`enhancement` 等）。
```sh
jq -r '.labels[] | [.name, .color, .description] | @tsv' governance/labels.json |
while IFS="$(printf '\t')" read -r name color description; do
  gh label create "$name" --color "$color" --description "$description" -R hans950501/UL0501 </dev/null
done
```

## 3. Actions 唯讀權限
```sh
gh api -X PUT repos/hans950501/UL0501/actions/permissions/workflow -f default_workflow_permissions=read -F can_approve_pull_request_reviews=false
```

## 4. 掃描與警示
到 Settings → Advanced Security，確認 Secret scanning、Push protection、Dependabot alerts 都開著。

## 5. 主分支規則
等 `final-gate` 在 GitHub 上成功一次再套用：
```sh
gh api -X POST repos/hans950501/UL0501/rulesets --input governance/ruleset-main.json
gh api repos/hans950501/UL0501/rules/branches/main
```
效果：必須走 PR、檢查要通過、對話要解決、只用 squash 合併，禁止強制推送和刪除。核准人數是 0，因為不能核准自己的 PR。要退回，就到 Settings → Rules 刪掉這條規則。
再用一個故意失敗的 PR 確認真的合併不了。

## 仍然擋不住的事
- AGENTS.md 和 PR 勾選清單只是約定。
- PR 可以改掉自己的檢查；動到 `.github/` 或測試的 PR 要親自看。
- 大型作戰等流程沒有自動測試，只能靠實機驗證。
- 有管理權限的帳號或 AI 可以改掉規則。給 AI 的憑證不要有管理權限。
