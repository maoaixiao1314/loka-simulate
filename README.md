# 行为模拟服务

LokaWorld 的后端把问题、选项、人群和人数发过来；这里算出人群会怎么选，再把比例交回去。
提问、结论和报告都仍在 LokaWorld。

    LokaWorld 后端 ──HTTP──> 本服务 ──HTTP──> 行为模型（OpenAI 格式的通道，或 gpu/score_server.py）

## 一次模拟怎么算

1. 从 12,482 位真实美国受访者（GSS 2018–2024）里抽出 `profile_types` 种人。
2. 问行为模型每种人选各项的概率。每种选项顺序都问一遍再平均，因为模型偏爱某些位置。
3. 把概率存成表，放大到 `size` 人。每人属于一个约 1,000 人的圈子，每轮看圈子里上一轮的选择。圈子之间互不影响。

**“周围人影响有多大”取自公开的真实实验，不是问模型得来的；整体结果还没有用真实行为校准过。**

## 部署

需要一台装好 Docker 的服务器，不需要显卡。服务用 HTTPS 对外，因为请求里可能有用户的 Twin 资料。

1. 把一个域名解析到这台服务器，开放 80 和 443 端口。
2. 复制配置并填写。密钥只写在服务器的 `.env` 里，不进 Git：

```bash
cp .env.example .env && chmod 600 .env
```

`BEHAVIOR_API_KEY` 可以这样生成：

```bash
openssl rand -hex 32
```

3. 检查模型通道，通过后再继续：

```bash
docker compose run --rm --build sim python -m behavior_sim.check
```

4. 启动。证书由 Caddy 自动申请：

```bash
docker compose --profile https up -d --build
```

5. 检查。应返回 `{"ok":true,"fake":false}`：

```bash
curl https://你的域名/health
```

服务器上已经有 Nginx 等占用 80/443 时，去掉 `--profile https`，让它转发到 `127.0.0.1:18100`。

## 接到 LokaWorld

在 LokaWorld 后端的 `.env` 里填好，再重启后端：

```
BEHAVIOR_SIM_URL=https://你的域名
BEHAVIOR_SIM_KEY=（与这里的 BEHAVIOR_API_KEY 相同）
```

不填时页面不显示人群模拟，其他流程不变。LokaWorld 后端在 Docker 里，不要填 `127.0.0.1`，那是它自己。

## 更新

```bash
git pull && docker compose --profile https up -d --build
```

- 更新会重启服务，正在跑的模拟会丢；那份 LokaWorld 报告照常完成，只是没有人群结果。
- 地址和密钥不变，就不用动 LokaWorld。
- 改了接口的字段，要和 LokaWorld 的 `backend/app/services/behavior_link.py` 一起改。只增加可选字段是安全的。
- 换了模型权重但模型名没变，要改 `BEHAVIOR_MODEL_REVISION`，否则会用到旧模型存下的答案。

退回旧版：`git checkout <旧提交>` 后再执行 `docker compose --profile https up -d --build`。

## 模型通道的要求

- OpenAI 格式，支持 `logprobs` 和 `top_logprobs: 20`。没有概率时服务会报错，不会改用“最可能的答案”。
- 支持 `chat_template_kwargs: {"enable_thinking": false}`，或本来就不输出思考过程。
- 跨公网要用 HTTPS 或 SSH 隧道。

## 本地启动（假数据）

```bash
pip install -r requirements.txt
```

```bash
BEHAVIOR_MODEL=fake BEHAVIOR_API_KEY=local-dev-key-123456 uvicorn behavior_sim.app:create_app --factory --port 18100 --no-access-log
```

假数据只用于对接，结果里 `is_fake` 为 true。服务不会在模型出错时自动改用假数据。

## 接真模型：自己在显卡上启动

把 `BEHAVIOR_MODEL` 设为 `http`。在 GPU 机器上每张卡启动一个（会先拿训练同事的显卡锁，卡被占用就退出）：

```bash
BEHAVIOR_MODEL_TOKEN=... bash gpu/start.sh 2 18090
```

再按 `.env.example` 配好本服务。模型端只监听 127.0.0.1，跨机器用 SSH 隧道。换模型用 `MODEL_DIR`、`ADAPTER_DIR`。

只跑一轮时，10 亿人不用显卡也只要约 9 秒（Mac 实测，不含问模型的时间）；轮数越多越慢。本服务只能开一个进程（不要加 `--workers`），任务记录在内存里，重启会丢。

## 接口

所有 `/v1` 请求都带 `Authorization: Bearer <BEHAVIOR_API_KEY>`，只从 LokaWorld 后端调用，不要放进浏览器。

| 请求 | 作用 |
|---|---|
| `POST /v1/simulations` | 开始，返回 `job_id`（202）；排队满返回 429 |
| `GET /v1/simulations/{job_id}` | 状态、进度、结果 |
| `DELETE /v1/simulations/{job_id}` | 取消 |
| `GET /v1/population` | 可以用来筛选人群的字段和取值 |

请求：

```json
{
  "question": "这个人会怎么用这笔钱？",
  "situation": "这个人手里有 $15,000 闲钱，同时还有高息债。",
  "scope": "personal",
  "options": ["提前还高息债", "买标普 500", "Gap 半年"],
  "population": {"description": "有高息债的在职成年人", "country": "US", "filters": {"employment": ["Employed"]}},
  "size": 10000,
  "rounds": 6,
  "twin": {"role": "", "about": "", "memories": [], "boundaries": []}
}
```

- `rounds` 传 1 时每个人只选一次。大于 1 时，从第二轮起每个人会看到自己圈子（约 1000 人）里各选项的比例，再重新选。LokaWorld 用 4 轮。轮数不影响问模型的次数。
- 互相影响的力度不问模型（实测它会夸大从众，三轮就从 76% 变成 99%），取自真实实验：7 个酒店毛巾实验（Scheibehenne 等 2016）和苏黎世大学捐款实验（Frey 与 Meier 2004）。算法和换算见 `behavior_sim/engine.py` 开头。这些实验和被模拟的题不是同一件事，所以结果里带有力度最弱和最强时的比例（`influence`）。
- `question` 要问“这个人会怎么做”，不要问“哪个更好”。
- `description` 只是告诉模型这群人是谁；真正挑人的是 `filters`。
- 人数上限：personal 1 亿，world 10 亿，polymarket 1 亿；美国人群不超过 2.59 亿。
- 全球人群还没有资料。要用美国受访者代替，须同时传 `"country": "WORLD"` 和 `"allow_proxy": true`，页面也要写明。
- `twin` 只能用于 personal，不要传姓名。Twin 内容不写日志、不进缓存。

结果里要用的字段：`shares`（各选项比例）、`by_round`（第一轮是互相影响之前）、`influence`、`by_group`、`changed_mind`、`twin_probs`、`profile_types`、`model_version`、`warnings`。

`warnings`：

| 值 | 页面怎么说 |
|---|---|
| `fake_model` | 这是测试数据 |
| `us_respondents_stand_in_for_world` | 用美国受访者代替全球人群 |
| `model_gives_almost_everyone_the_same_answer` | 模型认为几乎所有人都会选同一项，参考价值低 |
| `not_calibrated_against_real_behaviour` | 尚未用真实行为校准（目前总会出现） |

失败或取消时，LokaWorld 应跳过这一步继续出结论，并写明“本次没有行为模拟”。

## 测试

```bash
pip install pytest && pytest -q
```

人群数据来源：General Social Survey，NORC at the University of Chicago，主要由美国国家科学基金会资助。使用时须注明。
