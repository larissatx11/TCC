# TCC - China-Fundus-CIMT

## Gerar pesos finais para custo computacional e CAD

Use `notebooks/05_modelos_finais.ipynb`. Primeiro confira o plano com
`EXECUTAR_TREINAMENTO = False`; depois altere para `True` para treinar.
São gerados pesos separados para `full` e `partial` de cada arquitetura
com resultados completos, sem sobrescrever os CSVs da validação cruzada.

Alternativa pelo terminal, na raiz do projeto, no mesmo ambiente do treinamento:

```bash
python -m cimt_experiment.final_models --device cuda:0
python -m cimt_experiment.final_models --device cuda:0 --execute
```

O primeiro comando só salva o plano. O segundo retreina sequencialmente,
em processos independentes. Para começar com apenas uma configuração, acrescente
`--models mobilenetv3_small --strategies partial`. Para CPU, use `--device cpu`.
No Docker, execute os comandos no terminal do contêiner Jupyter ou use
`docker compose exec jupyter python -m cimt_experiment.final_models --execute`
se o serviço Jupyter tiver esse nome no seu Compose.

A combinação final é a **mais frequente entre as vencedoras dos folds**, conforme
as colunas `selected_*` do `fold_metrics.csv` original de cada execução.
O código cruza essas escolhas com `trials.csv` para conferir sua consistência.
Empates de frequência usam a maior AUC média de **validação interna** sobre
todos os folds, não apenas aqueles vencidos pela combinação; persistindo o empate,
usa-se a menor perda média e depois a tupla numérica dos hiperparâmetros.
Métricas de teste não entram na seleção. A configuração original é preservada.
Um holdout seleciona o número de épocas pela menor perda, e o modelo é então
reinicializado e treinado em toda a coorte. Esses pesos **não devem ser usados
para recalcular a acurácia/AUC nos antigos folds de teste**; destinam-se ao
benchmark de inferência e ao CAD, cuja validação externa continua necessária.

Saídas em `resultados/modelos_frequencia`: `<modelo>_<estrategia>.pt`, metadados `.json`,
ranking e origem em `.selection.json`, logs `.log` e integridade em
`.completed.json`. Reexecutar pula checkpoints concluídos e íntegros.
O plano registra também a frequência, a proporção dos folds e a ocorrência de
empate. A pasta nova preserva os planos/pesos antigos de `resultados/modelos`.
Seleções diferentes exigem outra pasta `--output`. Se houver múltiplas execuções
para a mesma rede, escolha explicitamente as pastas com `--runs pasta1 pasta2`.
Grades incompletas, NaNs, folds ausentes e duplicados são recusados.
Após um encerramento forçado, só remova `.final_models.lock` quando tiver
confirmado que nenhum launcher ou treinamento dessa rotina permanece ativo.
Não rode essa rotina junto com outro treinamento na mesma GPU.

Na seção 6 de `notebooks/04_resultados.ipynb`, a célula do catálogo verifica
os pesos existentes e **gera automaticamente apenas os ausentes** antes do
benchmark. Usa as pastas das execuções concluídas selecionadas na seção 2,
evitando tentativas antigas interrompidas. `DISPOSITIVO_TREINO_FINAL` define
a GPU do retreino (padrão `cuda:0`). Essa etapa exige os dados processados,
pode demorar e não deve rodar junto com outro treino. Os logs ficam na pasta
de pesos. Reexecutar preserva os checkpoints concluídos; arquivos incompletos
ou inconsistentes exigem revisão e nunca são sobrescritos automaticamente.

Para apenas carregar os pesos já concluídos, sem iniciar treinamento:

```python
from cimt_experiment.final_models import completed_checkpoints
CHECKPOINTS_APLICACAO = completed_checkpoints(ROOT / 'resultados/modelos_frequencia')
```

O tempo registrado no retreino final não substitui os tempos da busca de
hiperparâmetros ou dos folds originais. A latência deve ser medida separadamente
pelo benchmark, com o mesmo dispositivo e protocolo para todas as configurações.

Projeto experimental orientado por notebooks e executado em Docker com GPU NVIDIA.
Não é necessário criar `.venv` nem instalar Python no Windows.

O [sistema Arteria em Streamlit](apps/cad/README.md) tem um serviço
Docker separado e opcional. Pode ser executado em CPU ou GPU, sem pesos treinados.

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
wheel `cu128` do PyTorch, enquanto o driver da GPU é fornecido pela
máquina por meio do NVIDIA Container Toolkit. Isso evita manter duas cópias de CUDA/cuDNN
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
5. `03_pipeline_completo.ipynb` — executa a metodologia completa do TCC em uma GPU;
6. `04_resultados.ipynb` — lê os CSVs e faz a análise estatística.

## Estrutura usada

```text
Dataset/              imagens e metadados brutos
notebooks/            fluxo experimental principal
config.yaml           baseline da metodologia
src/cimt_experiment/  funções auxiliares importadas pelos notebooks
data/processed/       imagens pré-processadas em disco
data/splits/          divisões reproduzíveis das 3 repetições × 10 folds
resultados/results/    resultados em CSV, organizados por arquitetura
resultados/training_logs/ saída textual de cada arquitetura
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
versões PyTorch/CUDA/cuDNN e custo computacional.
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

O notebook `03` executa os seis backbones convencionais e o RETFound: full/partial fine-tuning,
3 × 10 folds, holdout interno, grade de 8 combinações, Focal Loss e teste isolado. Cada backbone
é executado e armazenado separadamente; ao reabrir o notebook, modelos já concluídos são
ignorados e o modelo interrompido continua automaticamente.

### Execução em uma GPU

O notebook `03` usa uma única GPU. Os batches da grade continuam sendo exatamente 8 e 16
pacientes, preservando a metodologia científica.

O Jupyter funciona apenas como lançador. Cada backbone é treinado em um processo Python novo e,
ao terminar, esse processo libera integralmente seu contexto CUDA, modelos, DataLoaders e workers
antes do próximo backbone. A execução também recusa iniciar se detectar outro
`cimt_experiment.cli train` ativo, evitando dois treinamentos acidentais na mesma GPU.

OD e OE continuam produzindo embeddings separados, mas suas imagens são reunidas ao longo da
dimensão do batch antes do backbone. Uma única chamada processa as duas metades e, em seguida, os
embeddings são separados e fundidos na ordem OD/OE. Isso preserva o backbone compartilhado e evita
duas execuções consecutivas dos mesmos buffers de BatchNorm dentro de um passo.

`MODO_PILOTO = True` testa ResNet50 com 1 fold, 2 combinações, estratégias full/partial e 20
épocas. Para a metodologia completa, use `MODO_PILOTO = False`. Deixe
`FORCAR_NOVA_EXECUCAO = False`: modelos e folds concluídos são reutilizados automaticamente e o
fold interrompido é refeito. A saída não usa barra de progresso; mostra uma linha por época e fica
salva em `resultados/training_logs/`.

O processo novo recebe `TORCH_CUDNN_V8_API_DISABLED=1`, usa algoritmos cuDNN determinísticos e
limita as threads internas da CPU. Essas são escolhas de execução/reprodutibilidade e não alteram
arquitetura, dados, hiperparâmetros ou protocolo estatístico. O `CUDA_LAUNCH_BLOCKING` não é usado
no experimento final porque é somente uma ferramenta de diagnóstico e reduz muito o desempenho.

`training.num_workers: 4` significa quatro workers para a única GPU. O valor pode ser comparado
por tempo depois de um piloto estável, mas não deve ser aumentado durante uma execução já iniciada.

Durante o treino, uma conferência rápida em outro terminal é:

```bash
watch -n 1 nvidia-smi
```

Se ocorrer um travamento total e for necessário reiniciar a máquina, o arquivo em
`resultados/training_logs/` preservará a saída até a última linha concluída. Depois do reboot,
procure erros do kernel/driver do boot anterior:

```bash
sudo journalctl -k -b -1 | grep -Ei 'NVRM|Xid|oom|segfault|watchdog|pcie'
```

Um travamento completo do sistema pode ocorrer abaixo do processo Python (driver, PCIe, fonte,
temperatura ou kernel); por isso nenhum `try/except` garante recuperação. O tratamento implementado
cobre exceções Python e interrupções normais, encerra os workers do processo atual e preserva os
folds já concluídos e os diagnósticos disponíveis.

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

Como o RETFound usa um ViT-Large, seu treinamento ativa automaticamente gradient checkpointing,
que reduz a VRAM recalculando ativações durante o backward. Todas as arquiteturas, inclusive o
RETFound, permanecem integralmente em `float32`; os batches 8/16, splits, loss, épocas e protocolo
de seleção não mudam. O `fold_metrics.csv` registra a precisão, o checkpointing e a configuração
do allocator usados em cada resultado.
