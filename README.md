# TCC - China-Fundus-CIMT

Projeto experimental orientado por notebooks e executado em Docker com GPU NVIDIA.
Não é necessário criar `.venv` nem instalar Python no Windows.

## Antes da primeira execução

No Windows, instale:

1. o driver NVIDIA atualizado;
2. Docker Desktop usando o backend WSL 2;
3. o suporte de GPU do Docker Desktop.

Em uma máquina Linux, também é necessário configurar o NVIDIA Container Toolkit.
O dataset deve permanecer em `Dataset/`, conforme os caminhos de `config.yaml`.

No Linux, confirme que o runtime NVIDIA aparece em
`docker info --format '{{json .Runtimes}}'`. Se ele estiver ausente, configure-o
com `sudo nvidia-ctk runtime configure --runtime=docker` e reinicie o Docker
somente com autorização do administrador da máquina.

## Iniciar o JupyterLab

Abra o PowerShell na raiz deste projeto e execute:

```powershell
docker compose up --build
```

Depois, acesse [http://127.0.0.1:8888](http://127.0.0.1:8888) e use o token:

```text
tcc123
```

Pelo AnyDesk, execute o Docker na máquina de testes e abra esse endereço no navegador
da própria máquina remota. Para encerrar, pressione `Ctrl+C` no terminal e execute:

```powershell
docker compose down
```

O projeto inteiro é montado em `/workspace`. Por isso, tudo o que for salvo no
Jupyter aparece imediatamente na pasta do Windows, inclusive os CSVs de resultados.
Excluir o contêiner não apaga o dataset, os pré-processados nem os resultados.

Se `requirements.txt`, `Dockerfile` ou `pyproject.toml` mudar, reconstrua a imagem:

```powershell
docker compose up -d --build
```

O Dockerfile usa uma base Python mínima. As bibliotecas CUDA de usuário vêm do
wheel `cu129` do PyTorch, enquanto o driver da GPU é fornecido pela máquina por
meio do NVIDIA Container Toolkit. Isso evita manter duas cópias de CUDA/cuDNN
dentro da mesma imagem. Não use `--no-cache` rotineiramente: ele força novamente
o download de vários gigabytes do PyTorch.

## Conferir a GPU

Comece pelo notebook `01_dados_e_preprocessamento.ipynb`. A primeira célula de código mostra
a versão do PyTorch, a versão CUDA e o nome da GPU. Também é possível testar pelo terminal:

```powershell
docker compose run --rm jupyter nvidia-smi
```

Se `torch.cuda.is_available()` retornar `False`, o problema está na integração entre
driver, Docker/WSL 2 e GPU; não no código do experimento.

## Ordem dos notebooks

1. `00_comparacao_preprocessamentos.ipynb` — documenta a escolha entre resize, CLAHE verde e CLAHE RGB;
2. `01_dados_e_preprocessamento.ipynb` — confere a GPU, os dados, o pipeline C e os splits;
3. `00_comparacao_mlps.ipynb` — seleciona a MLP classificadora e o ramo demográfico;
4. `02_piloto_uma_rede.ipynb` — testa uma rede com logs por época;
5. `02b_teste_ddp_duas_gpus.ipynb` — valida CUDA, NCCL e sincronização nas duas GPUs;
6. `03_pipeline_completo.ipynb` — executa a metodologia completa do TCC;
7. `04_resultados.ipynb` — lê os CSVs e faz a análise estatística.

## Estrutura usada

```text
Dataset/              imagens e metadados brutos
notebooks/            fluxo experimental principal
config.yaml           baseline da metodologia
src/cimt_experiment/  funções auxiliares importadas pelos notebooks
data/processed/       imagens pré-processadas em disco
data/splits/          divisões reproduzíveis das 3 repetições × 10 folds
resultados/results/    resultados em CSV, organizados por arquitetura
resultados/monitoring/ histórico opcional de GPU/RAM quando habilitado
resultados/ddp_logs/   stdout e stderr separados de cada rank do torchrun
resultados/checkpoints checkpoints opcionais; a pasta só existe se forem ativados
legacy/               versão antiga, mantida apenas para consulta
```

## Pré-processamento

O pré-processamento é offline: percorre todas as imagens, remove as bordas, aplica CLAHE
separadamente nos três canais RGB e redimensiona para 224 × 224. Esse pipeline foi selecionado
pela comparação pareada de 10 folds. As imagens ficam em
`data/processed/preprocessing_comparison/C_clahe_rgb/`. Durante o treinamento elas são apenas
carregadas, normalizadas e, no conjunto de treino, submetidas ao data augmentation.

O arquivo `_preprocessing.json` registra os parâmetros usados. Uma nova variante deve usar uma
pasta diferente para não misturar imagens processadas de formas distintas.
O parâmetro `preprocessing.selected_pipeline` em `config.yaml` aceita `A_resize`,
`B_clahe_green` ou `C_clahe_rgb` e sincroniza automaticamente o modo CLAHE e a pasta lida.

## Resultados

Cada execução cria somente os arquivos necessários:

```text
resultados/results/<arquitetura>/<data_e_experimento>/
├── config.yaml             configuração exata utilizada
├── trials.csv              combinações, validação, épocas, tempos e memória de treino
├── fold_metrics.csv        métricas, seleção, tempos, parâmetros e memória por fold
└── test_predictions.csv    probabilidade de cada paciente no teste
```

`resultados/results/runs.csv` lista as execuções. Comparações Wilcoxon/Holm são gravadas em
`resultados/results/comparisons/`. Logs de época aparecem nas células, mas não são gravados.
O `trials.csv` registra preparação, treino, validação, duração total e pico de memória de cada
combinação da grade. O `fold_metrics.csv` registra a duração da busca completa, os tempos da
combinação vencedora, avaliação do teste, pacientes por segundo, dispositivo, precisão
computacional, tamanho da imagem, workers, tamanhos dos conjuntos, quantidade de parâmetros,
versões PyTorch/CUDA/cuDNN/NCCL e os arquivos de log/monitor correspondentes.
O tempo de teste inclui carregamento dos lotes e cálculo das métricas; a latência isolada para a
aplicação continua sendo medida pelo benchmark de inferência do notebook `04`.
As seleções preliminares das MLPs ficam separadas em
`resultados/mlp_comparison/validation_metrics.csv`.
Checkpoints por fold ficam desativados por padrão para evitar centenas de arquivos grandes;
nesse modo, a pasta `resultados/checkpoints` nem sequer é criada. O peso final escolhido para
a aplicação é salvo separadamente em `resultados/best_model.pt` pelo treinamento final.
Se uma execução longa for interrompida, basta executar novamente a célula: o código encontra
automaticamente a execução com configuração idêntica, pula os folds que já possuem métricas
finais e refaz somente o fold que estava em andamento. O `run_id` permanece apenas como chave
interna de rastreabilidade; não é necessário copiá-lo para continuar.

## Piloto e experimento final

O notebook `02` começa com uma MobileNet, as duas estratégias, um fold, uma combinação e três
épocas. Ao alterar `MODO_RAPIDO = False`, a mesma rede usa as duas estratégias, os 30 folds e a
grade completa, tornando-se metodologicamente equivalente ao recorte dessa rede no experimento final.

O notebook `03` executa primeiro os seis backbones convencionais: full/partial fine-tuning,
3 × 10 folds, holdout interno, grade de 8 combinações, Focal Loss e teste isolado. O RETFound
fica adiado para uma execução isolada posterior, evitando que o foundation model comprometa a
estabilidade desta etapa. Cada backbone é executado e armazenado separadamente; ao reabrir o
notebook, modelos já concluídos são ignorados e o modelo interrompido continua automaticamente.

### Duas GPUs com DDP

O notebook `03` usa `torchrun` e `DistributedDataParallel` (DDP): existem dois processos, cada
um controla uma RTX 3090, recebe uma parte diferente do batch e sincroniza os gradientes a cada
passo. Isso é diferente da versão anterior, que executava dois modelos independentes ao mesmo
tempo. Os modelos continuam sequenciais e os resultados permanecem em uma pasta por arquitetura.

O valor de `batch_size` da grade é **global**. Com duas GPUs, batch 8 significa 4 pacientes por
GPU e batch 16 significa 8 por GPU. Preservar o batch global evita mudar silenciosamente a
otimização em relação ao experimento de uma GPU. O treino usa `DistributedSampler` e chama
`set_epoch`; validação e teste usam shards sem preenchimento, portanto nenhum paciente é duplicado
no cálculo das métricas. Apenas o rank 0 escreve CSVs e checkpoints.

O projeto mantém `SyncBatchNorm` desativado. Nesse ambiente, o coletivo nativo dessa camada
causou um `SIGSEGV` após várias épocas, sem registro de Xid, OOM ou falha PCIe no kernel. As CNNs
usam BatchNorm normal durante o treino e, antes de cada validação e teste, o código transmite os
buffers acumulados do rank 0 para os demais ranks. Assim, early stopping, métricas e estado salvo
usam exatamente as mesmas médias e variâncias nas duas GPUs. Isso não interfere na sincronização
dos gradientes feita pelo DDP. `broadcast_buffers` também permanece desativado: transmitir esses
mesmos buffers automaticamente antes de cada forward seria redundante e apresentou instabilidade
com o backbone compartilhado entre OD e OE. A opção usada fica registrada em `fold_metrics.csv`.

Antes da execução completa, mantenha `MODO_PILOTO_DDP = True`: o notebook testa ResNet50 com
1 fold, 1 combinação e 20 épocas. Esse teste mais longo é intencional, pois a falha anterior do
SyncBatchNorm só apareceu depois de várias épocas. Depois de confirmar que as duas GPUs avançam e
que os arquivos foram gravados, troque para `False`. O experimento completo continua
automaticamente após uma interrupção, pulando folds finalizados. Antes do piloto, encerre kernels
de outros notebooks que estejam usando CUDA; não execute outro treinamento em paralelo ao DDP.

Antes até desse piloto com dados reais, execute `02b_teste_ddp_duas_gpus.ipynb`. Ele usa uma rede
e dados artificiais, leva poucos segundos e confirma que NCCL, `DistributedSampler`, all-reduce e
as duas réplicas funcionam. O teste não baixa pesos nem altera os CSVs científicos.

O launcher usa `--max-restarts=0` intencionalmente. Diferentemente do exemplo de tolerância a
falhas do PyTorch, o projeto não salva modelo e otimizador a cada época: uma interrupção refaz
somente o fold que estava incompleto e preserva os folds terminados. Um reinício automático poderia
repetir imediatamente uma falha de driver ou hardware; por isso ele exige uma nova execução da
célula depois que a causa for conferida.

`training.num_workers: 4` é dividido em 2 workers por rank. Esse valor é deliberadamente
conservador para o primeiro piloto. Se o monitor mostrar GPUs esperando dados, teste 8 (4 por
rank) e mantenha o que reduzir o tempo por época; aumentar workers indefinidamente pode piorar
I/O, consumir mais RAM e não aumenta a capacidade computacional das GPUs.

O launcher ativa o watchdog e o flight recorder do NCCL. Se uma comunicação coletiva parar de
responder, o processo é abortado em vez de ficar preso indefinidamente. `Ctrl+C` na célula encerra
o grupo completo. Os logs completos de cada rank ficam em `resultados/ddp_logs/`.

O coletor de `resultados/monitoring/` não é uma tela e não é necessário para o DDP: é somente um
processo leve que grava um histórico em CSV. Ele fica desativado por padrão em
`monitoring.enabled: false`. Para acompanhamento ao vivo, o terminal com `watch -n 1 nvidia-smi`
é suficiente. Ative o coletor apenas se quiser preservar uso, memória, temperatura, potência,
clocks, RAM e swap para analisar depois de uma falha.

Durante o treino, uma conferência rápida em outro terminal é:

```bash
watch -n 1 nvidia-smi
```

Se ocorrer um travamento total e for necessário reiniciar a máquina, o CSV mostrará o estado até
a última coleta. Depois do reboot, procure erros do kernel/driver do boot anterior:

```bash
sudo journalctl -k -b -1 | grep -Ei 'NVRM|Xid|oom|segfault|watchdog|pcie'
```

Um travamento completo do sistema pode ocorrer abaixo do processo Python (driver, PCIe, fonte,
temperatura ou kernel); por isso nenhum `try/except` garante recuperação. O tratamento implementado
cobre exceções Python, timeouts/desincronizações NCCL e interrupções normais, preservando os folds
já concluídos e os diagnósticos disponíveis.

## Ativar o RETFound

O projeto usa o peso oficial `RETFound_mae_natureCFP`, próprio para fotografias coloridas de
fundo de olho. Não é necessário clonar o repositório RETFound. Antes do primeiro treinamento:

1. crie uma conta no Hugging Face;
2. abra `https://huggingface.co/YukunZhou/RETFound_mae_natureCFP` e aceite as condições;
3. crie um token com permissão de leitura;
4. crie, na raiz deste projeto, um arquivo `.env` contendo somente:

```text
HF_TOKEN=hf_seu_token_aqui
```

Ao construir o RETFound pela primeira vez, o peso é baixado automaticamente. O cache fica em
`data/huggingface/`, fora da imagem Docker e do Git, e é reutilizado em todos os folds. Depois
do primeiro download, a execução pode ser feita sem internet. Nunca coloque o token no
`config.yaml`, em notebooks ou em arquivos de resultados.
